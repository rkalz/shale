#!/usr/bin/env python3
"""Pass-rate-aware RLVR rollout allocation (arXiv:2612.47910).

Tracks per-prompt empirical pass rates across GRPO rounds and prioritizes
informative (0 < p < 1) prompts while cooling down repeated all-0 / all-1
dead groups using Efraimidis-Spirakis weighted sampling without replacement.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


class PassRateTracker:
    """Tracks per-prompt pass rate EMA and zero-variance streak across rounds."""

    def __init__(self, ema_alpha: float = 0.5) -> None:
        self.ema_alpha = ema_alpha
        self.stats: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def key_for(domain: str, item: Dict[str, Any]) -> str:
        return f"{domain}:{item.get('id', '')}"

    def record_group(self, key: str, n_pass: int, n_total: int, has_var: bool, rnd: int) -> None:
        if n_total <= 0:
            return
        p = float(n_pass) / float(n_total)
        st = self.stats.get(key)
        if st is None:
            self.stats[key] = {
                "attempts": 1,
                "passes": int(n_pass),
                "total": int(n_total),
                "ema_p": p,
                "last_round": int(rnd),
                "zero_var_streak": 0 if has_var else 1,
            }
            return
        st["attempts"] += 1
        st["passes"] += int(n_pass)
        st["total"] += int(n_total)
        st["ema_p"] = (1.0 - self.ema_alpha) * float(st["ema_p"]) + self.ema_alpha * p
        st["last_round"] = int(rnd)
        st["zero_var_streak"] = 0 if has_var else (int(st["zero_var_streak"]) + 1)

    def weight(self, key: str, rnd: int) -> float:
        st = self.stats.get(key)
        if st is None or int(st["attempts"]) == 0:
            return 1.0
        streak = int(st["zero_var_streak"])
        ema_p = float(st["ema_p"])
        if streak == 0 and 0.0 < ema_p < 1.0:
            return max(0.25, 4.0 * ema_p * (1.0 - ema_p)) * 1.25
        base = 0.15 / max(1, streak)
        gap = max(0, int(rnd) - int(st["last_round"]))
        if gap >= 4:
            rec = min(0.60, base + 0.15 * float(gap - 3))
            return max(base, rec)
        return base

    def _weighted_order(self, items: List[Any], weights: List[float], rng: random.Random) -> List[Any]:
        scored: List[Tuple[float, int, Any]] = []
        for idx, (it, w) in enumerate(zip(items, weights)):
            u = max(1e-12, rng.random())
            score = u ** (1.0 / max(1e-4, w))
            scored.append((score, idx, it))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [t[2] for t in scored]

    def order_pool(
        self,
        pool: List[Tuple[str, Dict[str, Any]]],
        rng: random.Random,
        rnd: int,
        enabled: bool = True,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        if not enabled or not pool:
            out = list(pool)
            rng.shuffle(out)
            return out
        weights = [self.weight(self.key_for(dom, item), rnd) for dom, item in pool]
        return self._weighted_order(pool, weights, rng)

    def order_claim_pairs(
        self,
        claim_pool: List[Tuple[str, Dict[str, Any]]],
        rng: random.Random,
        rnd: int,
        enabled: bool = True,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        if not claim_pool:
            return []
        by_pair: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        singles: List[Tuple[str, Dict[str, Any]]] = []
        for dom_it in claim_pool:
            pid = str(dom_it[1].get("pair_id", ""))
            if pid:
                by_pair.setdefault(pid, []).append(dom_it)
            else:
                singles.append(dom_it)
        groups: List[List[Tuple[str, Dict[str, Any]]]] = list(by_pair.values())
        if not enabled:
            rng.shuffle(groups)
            rng.shuffle(singles)
        else:
            g_weights = [
                sum(self.weight(self.key_for(d, it), rnd) for d, it in grp) / max(1, len(grp))
                for grp in groups
            ]
            groups = self._weighted_order(groups, g_weights, rng)
            s_weights = [self.weight(self.key_for(d, it), rnd) for d, it in singles]
            singles = self._weighted_order(singles, s_weights, rng) if singles else []
        out: List[Tuple[str, Dict[str, Any]]] = []
        for grp in groups:
            out.extend(grp)
        out.extend(singles)
        return out

    def summary(self) -> Dict[str, Any]:
        seen = len(self.stats)
        if seen == 0:
            return {"seen": 0, "informative": 0, "dead_zero": 0, "dead_full": 0, "mean_p": 0.0}
        informative = dead_zero = dead_full = 0
        sum_p = 0.0
        for st in self.stats.values():
            p = float(st["ema_p"])
            sum_p += p
            if int(st["zero_var_streak"]) > 0:
                if p <= 0.0:
                    dead_zero += 1
                elif p >= 1.0:
                    dead_full += 1
            elif 0.0 < p < 1.0:
                informative += 1
        return {
            "seen": seen,
            "informative": informative,
            "dead_zero": dead_zero,
            "dead_full": dead_full,
            "mean_p": sum_p / float(seen),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"ema_alpha": self.ema_alpha, "stats": self.stats}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PassRateTracker":
        tr = cls()
        if not path.exists():
            return tr
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            tr.ema_alpha = float(data.get("ema_alpha", 0.5))
            raw_stats = data.get("stats", {})
            if isinstance(raw_stats, dict):
                tr.stats = {str(k): dict(v) for k, v in raw_stats.items() if isinstance(v, dict)}
        return tr

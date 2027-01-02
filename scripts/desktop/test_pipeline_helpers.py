#!/usr/bin/env python3
"""Unit tests for pipeline_helpers CoQA repeat-rate and TIES tiebreak logic."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib import pipeline_helpers as PH  # noqa: E402


def _write_qa(path: Path, *, hp_f1: float, rep_pred_repeat: bool) -> None:
    preds = ["Yes, it is.", "Yes, it is.", "Yes, it is."] if rep_pred_repeat else ["Yes, it is.", "In 1998.", "In Paris."]
    doc = {
        "tasks": {
            "hotpot_distractor": {"summary": {"f1": hp_f1, "contains": hp_f1, "false_refusal_rate": 0.0}},
            "coqa_multiturn": {
                "summary": {"f1": 0.45, "contains": 0.45, "false_refusal_rate": 0.0},
                "records": [
                    {"id": "c1", "turn": i + 1, "pred": p}
                    for i, p in enumerate(preds)
                ],
            },
            "nq_open": {"summary": {"contains": 0.14, "false_refusal_given_hit": 0.0}},
        }
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


class TestPipelineHelpers(unittest.TestCase):
    def test_coqa_repeat_rate_and_composite_penalty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_clean = Path(td) / "clean.json"
            p_rep = Path(td) / "rep.json"
            _write_qa(p_clean, hp_f1=0.50, rep_pred_repeat=False)
            _write_qa(p_rep, hp_f1=0.50, rep_pred_repeat=True)
            self.assertEqual(PH.compute_coqa_repeat_rate(p_clean), 0.0)
            self.assertEqual(PH.compute_coqa_repeat_rate(p_rep), 1.0)
            self.assertGreater(PH.composite_qa_score(p_clean), PH.composite_qa_score(p_rep))

    def test_ties_sweep_tiebreak_prefers_lower_rep_and_higher_chat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            anchor = t / "a.sil"
            chat = t / "c.sil"
            think = t / "th.sil"
            m_fp32 = t / "m_fp32.sil"
            m_t158 = t / "m_t158.sil"
            for f in (anchor, chat, think):
                f.write_bytes(b"ok")

            def fake_run(_title, cmd, _cwd, _dry):
                if "--ties-merge" in cmd:
                    Path(cmd[cmd.index("--ties-merge") + 1]).write_bytes(b"fp32")
                elif "--quantize" in cmd:
                    Path(cmd[cmd.index("--quantize") + 2]).write_bytes(b"t158")

            def fake_qa(title, *_args, **_kw):
                out_json = _args[5]
                if "70_30" in title:
                    _write_qa(out_json, hp_f1=0.500, rep_pred_repeat=False)
                else:
                    # Slightly higher QA (+0.004 total) within tie_eps=0.02, same rep=0
                    _write_qa(out_json, hp_f1=0.5016, rep_pred_repeat=False)

            win_qa, _ = PH.run_ties_merge_sweep(
                shale="shale",
                fmt_win=lambda s: s,
                anchor_fp32=anchor,
                chat_fp32=chat,
                think_fp32=think,
                merged_fp32=m_fp32,
                merged_t158=m_t158,
                bpe=t / "b.silbpe",
                rag_open=t / "r.silrag",
                eval_qa_dir=t,
                eval_res_dir=t,
                tag="w18",
                density=0.2,
                scale=1.0,
                weight_grid=[(0.7, 0.3), (0.3, 0.7)],
                eval_backend="cpu",
                eval_kv="fp32",
                use_spawn_server=False,
                full_audit=False,
                repo=t,
                dry_run=False,
                run_cmd=fake_run,
                qa_gate=fake_qa,
            )
            self.assertTrue(m_t158.exists())
            self.assertTrue(win_qa.exists())
            win_data = json.loads(win_qa.read_text(encoding="utf-8"))
            self.assertAlmostEqual(win_data["tasks"]["hotpot_distractor"]["summary"]["f1"], 0.500, places=4)

    def test_expand_stages_inline_posttrain(self) -> None:
        import run_posttrain_pipeline as RP
        self.assertEqual(
            RP._expand_stages("cooldown,wsm,posttrain"),
            ["cooldown", "wsm", "sft", "branch_chat", "branch_think", "ties_merge", "hybrid_tune", "eval"],
        )
        self.assertEqual(
            RP._expand_stages("cooldown,sft,posttrain"),
            ["cooldown", "sft", "branch_chat", "branch_think", "ties_merge", "hybrid_tune", "eval"],
        )


if __name__ == "__main__":
    unittest.main()

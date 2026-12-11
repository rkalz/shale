// CLI: turn bench JSON reports into Markdown and check them against a baseline.
//   node build/web/js/scripts/web/web_analyze_cli.js [--baseline base.json] [--threshold 10] [--out docs/ports/web/BENCHMARKS.md] run1.json [run2.json ...]
// Exit code 1 if a verify check fails or decode tok/s regresses by more than --threshold %.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import type { BenchReport } from '../../src/bench/web_bench.js';
import { renderReport } from '../../src/bench/web_report.js';

function main(): void {
  const args = process.argv.slice(2);
  let baselinePath: string | undefined, threshold = 10, outPath: string | undefined;
  const files: string[] = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--baseline') baselinePath = args[++i];
    else if (args[i] === '--threshold') threshold = Number(args[++i]);
    else if (args[i] === '--out' || args[i] === '--md-out') outPath = args[++i];
    else files.push(args[i]);
  }
  if (!files.length) { console.error('usage: web_analyze_cli [--baseline base.json] [--threshold pct] [--out report.md] run.json...'); process.exit(2); }
  const baseline = baselinePath ? (JSON.parse(readFileSync(baselinePath, 'utf8')) as BenchReport) : undefined;
  let bad = 0; const mds: string[] = [];
  for (const file of files) {
    const rep = JSON.parse(readFileSync(file, 'utf8')) as BenchReport;
    const { md, failures } = renderReport(rep, baseline, threshold);
    mds.push(md); bad += failures.length;
  }
  const md = mds.join('\n\n---\n\n');
  if (outPath) {
    mkdirSync(path.dirname(outPath), { recursive: true });
    writeFileSync(outPath, md + '\n');
  } else {
    console.log(md);
  }
  process.exit(bad ? 1 : 0);
}
main();

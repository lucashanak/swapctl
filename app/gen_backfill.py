"""Backfill generation-only IQ durations onto results recorded before the split.

Old IQ results stored one `duration`: wall clock from the first question to the
end of judging. Judged answers need the judge model, llama-swap runs one big
model at a time, so that figure contained the judge's swap and work and varied
with how many answers needed judging rather than with the model under test.

The only trace of the moment judging began is llama-swap's own journal: when
the first judge request arrives it logs

    matrix: model=<judge> ... evict=[<tested model>] ...

Generation ran from the start of the run until that line. The start is not
logged (the model may already be loaded), so it is the result's finish time
minus its recorded wall duration. Both ends are second-resolution, so the
result is an estimate and says so; where the journal shows no such swap the
split is left unknown (`gen_duration: None`) — never guessed. The one exact
case is a registry result whose answers carry no judge verdict at all, which
had no judge work to exclude.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

METHOD_JOURNAL = "llama-swap journal: first model swap away from the tested model after run start"
METHOD_NO_JUDGE = "no judge verdicts recorded: wall clock is generation time"

# `-o short-unix` prefixes a "1762117021.123 host unit[pid]: " stamp.
_LINE = re.compile(
    r"^(?P<ts>\d+(?:\.\d+)?)\s.*?matrix: model=(?P<model>\S+)\s.*?evict=\[(?P<evict>[^\]]*)\]")
SLACK_S = 10.0


def parse_switches(journal_text: str) -> list[tuple[float, str, list[str]]]:
    """(unix ts, model switched to, models evicted) for each swap line."""
    out = []
    for line in journal_text.splitlines():
        m = _LINE.match(line)
        if m:
            evict = [e.strip() for e in m["evict"].replace(",", " ").split() if e.strip()]
            out.append((float(m["ts"]), m["model"], evict))
    return out


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def reconstruct(model_id: str, finished_at: str, wall: float | None,
                switches: list[tuple[float, str, list[str]]],
                judged_count: int | None = None) -> dict | None:
    """Fields to add to an old result, or None when nothing reliable exists."""
    if not wall or wall <= 0 or not finished_at:
        return None
    end = _epoch(finished_at)
    start = end - wall
    hits = sorted(ts for ts, to, ev in switches
                  if to != model_id and model_id in ev
                  and start - SLACK_S <= ts <= end + SLACK_S)
    if hits:
        # Clamp: second-resolution stamps can land marginally outside the run.
        judge_start = min(max(hits[0], start), end)
        gen = round(judge_start - start)
        return {"gen_duration": gen, "judge_duration": round(wall) - gen,
                "wall_duration": round(wall), "gen_duration_estimated": True,
                "gen_duration_method": METHOD_JOURNAL}
    if judged_count == 0:
        return {"gen_duration": round(wall), "judge_duration": 0, "judged_count": 0,
                "wall_duration": round(wall), "gen_duration_estimated": False,
                "gen_duration_method": METHOD_NO_JUDGE}
    return None


def _apply(entry: dict, found: dict | None, wall_key: str = "duration") -> bool:
    """Stamp `entry` in place. True when it changed."""
    if "gen_duration" in entry:
        return False
    wall = entry.get(wall_key)
    if found is None:
        entry["gen_duration"] = None
        entry["wall_duration"] = wall
        entry["gen_duration_method"] = "unrecoverable: no judge-swap trace in the journal"
        return True
    entry.update(found)
    entry["duration"] = found["gen_duration"]
    return True


def backfill_history(path: Path, switches, run_judged=lambda run_id: None) -> dict:
    stats = {"estimated": 0, "exact": 0, "null": 0, "skipped": 0}
    if not path.exists():
        return stats
    lines = path.read_text().splitlines()
    out = []
    for ln in lines:
        try:
            e = json.loads(ln)
        except ValueError:
            out.append(ln)
            continue
        if e.get("test_type") != "intelligence" or "gen_duration" in e:
            stats["skipped"] += 1
            out.append(ln)
            continue
        jc = run_judged(e["run_id"]) if e.get("run_id") else None
        found = reconstruct(e["model_id"], e.get("ts", ""), e.get("duration"), switches, jc)
        _apply(e, found)
        stats["null" if found is None else "exact" if not found["gen_duration_estimated"] else "estimated"] += 1
        out.append(json.dumps(e))
    path.write_text("\n".join(out) + "\n")
    return stats


def backfill_registry(records, save, switches) -> dict:
    """`records`: iterable of ModelRecord; `save(rec)` persists one."""
    stats = {"estimated": 0, "exact": 0, "null": 0, "skipped": 0}
    for rec in records:
        iq = (rec.test_results or {}).get("intelligence")
        if not isinstance(iq, dict) or "gen_duration" in iq:
            stats["skipped"] += 1
            continue
        details = iq.get("details") or []
        judged = sum(1 for d in details if d.get("judge")) if details else None
        if judged == 0 and iq.get("judge_model"):
            judged = None  # a judge ran but gave no verdicts: not provably judge-free
        found = reconstruct(rec.model_id, iq.get("tested_at", ""), iq.get("duration"), switches, judged)
        if found is not None and judged is not None:
            found.setdefault("judged_count", judged)
        _apply(iq, found)
        stats["null" if found is None else "exact" if not found["gen_duration_estimated"] else "estimated"] += 1
        save(rec)
    return stats


def read_journal() -> str:
    """Swap lines from the whole llama-swap journal (filtered here: journalctl -g is far slower)."""
    proc = subprocess.run(["journalctl", "-u", "llama-swap", "--no-pager", "-o", "short-unix"],
                          capture_output=True, text=True, check=True)
    return "\n".join(ln for ln in proc.stdout.splitlines() if "matrix: model=" in ln)


def main() -> None:  # python -m app.gen_backfill [swap-lines-file] [--apply]
    import sys
    from . import registry, runlog, tester
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    switches = parse_switches(Path(args[0]).read_text() if args else read_journal())
    print(f"{len(switches)} swap lines in the journal")
    if "--apply" not in sys.argv:
        print("dry run; pass --apply to write")
        return

    def run_judged(run_id):
        try:
            q = runlog.load_run(run_id)["questions"].values()
        except Exception:
            return None
        return sum(1 for r in q if r.get("judge"))

    print("history:", backfill_history(tester.HISTORY_PATH, switches, run_judged))
    print("registry:", backfill_registry(registry.list_all(), registry.upsert, switches))


if __name__ == "__main__":
    main()

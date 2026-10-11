"""Run a few internal-benchmark SQL questions several times against the live agent.

Spends LLM quota only on the questions you name, prints the SQL the agent generated for each
attempt, and writes NO result files (agent_results.json / internal_benchmark_results.md are
left untouched).

Usage (from the project folder; this file lives in evaluation/, which is mounted into the api container):
  docker compose exec -T api python evaluation/run_subset.py
  docker compose exec -T api python evaluation/run_subset.py --no-glossary
  docker compose exec -T api python evaluation/run_subset.py --ids an-06,mt-02 --n 5

--no-glossary   remove the "-- GLOSSARY" block from the schema prompt for this run only,
                so you can compare with and without it on the same questions.
--delay N       pause N seconds after every attempt (default 12) to stay under per-minute rate limits.
--wait N        when a 429 / quota error comes back, wait N seconds (default 65) and retry that attempt once.
                If it is still limited after the wait, the limit is probably a daily one and the run stops.

Add  -e LLM_FALLBACK_PROVIDER= -e LLM_FALLBACK_MODEL=  after "exec -T" to keep a single model answering.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import internal_benchmark as ib  # noqa: E402  (sets env defaults and the agent import paths)
from sqlalchemy import create_engine  # noqa: E402

QUOTA_MARKERS = ("429", "quota", "resource_exhausted", "rate limit")


def is_quota(msg: str) -> bool:
    m = (msg or "").lower()
    return any(k in m for k in QUOTA_MARKERS)


def strip_glossary(schema: str) -> str:
    """Drop everything from the '-- GLOSSARY' line up to (not including) the '-- RULES' line."""
    out, skipping = [], False
    for line in schema.splitlines():
        if line.startswith("-- GLOSSARY"):
            skipping = True
            continue
        if skipping and line.startswith("-- RULES"):
            skipping = False
        if not skipping:
            out.append(line)
    return "\n".join(out)


def short_sql(sql: str, head: int = 200, tail: int = 150) -> str:
    """One-line SQL; long statements show the start AND the end (truncation shows up at the end)."""
    s = " ".join((sql or "").split())
    return s if len(s) <= head + tail + 10 else f"{s[:head]} ... {s[-tail:]}"


def try_once(runner, question, wait, sleep=time.sleep):
    """Run one attempt. On a rate limit, wait and retry once.
    Returns (result_or_None, error_message_or_None, quota_still_exhausted)."""
    for attempt in (1, 2):
        try:
            return runner(question), None, False
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if is_quota(msg):
                if attempt == 1:
                    print(f"       rate/quota limit hit; waiting {wait}s, then retrying once...")
                    sleep(wait)
                    continue
                return None, msg, True
            return None, msg, False
    return None, "unknown error", False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="an-02,an-06,mt-02,mt-10", help="comma-separated question ids")
    ap.add_argument("--n", type=int, default=3, help="attempts per question")
    ap.add_argument("--no-glossary", action="store_true", help="remove the GLOSSARY block for this run")
    ap.add_argument("--delay", type=float, default=12, help="seconds to pause after each attempt")
    ap.add_argument("--wait", type=float, default=65, help="seconds to wait after a 429 before retrying once")
    a = ap.parse_args()

    import audit
    import sql_agent
    audit.ensure_schema()

    if a.no_glossary:
        before = sql_agent.SCHEMA_SUMMARY
        sql_agent.SCHEMA_SUMMARY = strip_glossary(before)
        print("[setup] glossary removed for this run" if sql_agent.SCHEMA_SUMMARY != before
              else "[setup] NOTE: no GLOSSARY block found in SCHEMA_SUMMARY, nothing removed")
    else:
        print("[setup] glossary present" if "-- GLOSSARY" in sql_agent.SCHEMA_SUMMARY
              else "[setup] NOTE: no GLOSSARY block found in the code currently running")

    qs = json.load(open(ib.QFILE))
    by_id = {q["id"]: q for q in ib.all_sql_questions(qs)}
    wanted = [i.strip() for i in a.ids.split(",") if i.strip()]
    unknown = [i for i in wanted if i not in by_id]
    if unknown:
        print(f"[setup] unknown ids ignored: {unknown}")
    wanted = [i for i in wanted if i in by_id]

    ro = create_engine(os.environ["READONLY_DATABASE_URL"])
    results = {i: {"pass": 0, "fail": 0, "error": 0} for i in wanted}
    stopped = False

    for qid in wanted:
        q = by_id[qid]
        _, gold = ib.run_sql(ro, q["gold_sql"])
        print(f"\n=== {qid}: {q['question']}  (gold: {len(gold)} row(s))")
        for k in range(1, a.n + 1):
            r, err, exhausted = try_once(sql_agent.run, q["question"], a.wait)
            if err is not None:
                results[qid]["error"] += 1
                print(f"  #{k} ERROR  {err[:120]}")
                if exhausted:
                    print("\nStill rate-limited after waiting: probably a daily quota. Stopping so no calls are wasted.")
                    stopped = True
                    break
            else:
                got = [list(row.values()) for row in r.rows]
                ok = r.rejected_reason is None and ib.score_rows(gold, got)
                results[qid]["pass" if ok else "fail"] += 1
                detail = f"rejected: {r.rejected_reason}" if r.rejected_reason else f"{len(got)} row(s)"
                print(f"  #{k} {'PASS' if ok else 'FAIL'}  {detail}")
                print(f"       SQL: {short_sql(r.sql)}")
            if a.delay:
                time.sleep(a.delay)
        if stopped:
            break

    print("\n=== summary (pass / fail / error)")
    for qid, c in results.items():
        print(f"  {qid}: {c['pass']} / {c['fail']} / {c['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
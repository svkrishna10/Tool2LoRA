"""Fire-and-forget launcher for the *deployed* tool2lora app.

A call spawned on a deployed app runs entirely on Modal: it does not depend on this process, your
terminal or your laptop staying on. (A `modal run` job is tied to its local client, and killing that
client cancels it.)

  modal_run\\.venv\\Scripts\\modal deploy modal_run/app.py          # once, and after editing app.py
  modal_run\\.venv\\Scripts\\python modal_run/launch.py hyper_BC     # start a job, prints the call id
  modal_run\\.venv\\Scripts\\python modal_run/launch.py --status     # state of every launched job
  modal_run\\.venv\\Scripts\\python modal_run/launch.py --cancel <call_id>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "calls.json"
sys.path.insert(0, str(HERE))
from app import JOBS  # noqa: E402  (job definitions live in one place)


def ledger():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else []


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        print("jobs:", ", ".join(JOBS))
        return
    if args[0] == "--status":
        for c in ledger():
            fc = modal.FunctionCall.from_id(c["call_id"])
            try:
                codes = fc.get(timeout=0)
                state = f"finished, exit codes {codes}"
            except TimeoutError:
                state = "running"
            except Exception as e:  # cancelled / failed
                state = f"stopped ({type(e).__name__}: {e})"
            print(f"{c['job']:14s} {c['call_id']}  started {c['started']}  -> {state}")
        return
    if args[0] == "--cancel":
        modal.FunctionCall.from_id(args[1]).cancel()
        print("cancelled", args[1])
        return
    job = args[0]
    if job not in JOBS:
        raise SystemExit(f"unknown job {job!r}; choose from {', '.join(JOBS)}")
    fn = modal.Function.from_name("tool2lora", "run_commands")
    call = fn.spawn(JOBS[job], job)
    entry = {"job": job, "call_id": call.object_id, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    LEDGER.write_text(json.dumps(ledger() + [entry], indent=2))
    print(f"spawned {job}: {call.object_id}  (logs: Modal dashboard -> Apps -> tool2lora)")


if __name__ == "__main__":
    main()

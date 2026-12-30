"""Run the test on a free plan that has a daily request limit.

Run it once a day with the same model. The first run starts a log; later runs
resume the unfinished log, so finished answers are not asked for again. It does
one full run first (each scenario once, 156 requests). After that it does a
five-run replication of the paper (780 requests), kept in its own folder.

    python scripts/run_free.py groq/openai/gpt-oss-20b
"""

import sys
from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai import eval_retry
from inspect_ai.log import read_eval_log

from delegationcheck_inspect.task import delegationcheck

PAPER_EPOCHS = 5
# Stop at the first refused request. Allowing a few errors would let a log be marked
# "success" with answers still missing, and those would never be asked again.
OPTIONS = dict(max_samples=1, max_connections=1, max_retries=5, fail_on_error=True)


def log_dir_for(model: str, epochs: int = 1) -> str:
    """One folder per task version, epoch count and model, so old logs are never resumed."""
    runs = "" if epochs == 1 else f"-{epochs}x"
    return f"logs/v{delegationcheck().version}{runs}/{model.split('/')[-1]}"


def run(model, log_dir: str, epochs: int = 1) -> str:
    # Newest first, by the time stamp in the file name: file times are all the
    # same after a fresh git checkout, so they cannot be used to order logs.
    logs = sorted(map(str, Path(log_dir).glob("*.eval")), reverse=True)
    if logs:
        last = read_eval_log(logs[0], header_only=True)
        if last.status == "success":
            return "already complete"
        log = eval_retry(logs[0], log_dir=log_dir, **OPTIONS)[0]
    else:
        log = inspect_eval(
            delegationcheck(), model=model, epochs=epochs, reasoning_effort="medium", log_dir=log_dir, **OPTIONS
        )[0]
    # The newest log holds every finished answer, so older copies can go.
    newest = max(Path(log_dir).glob("*.eval"), key=lambda p: p.name)
    for old in Path(log_dir).glob("*.eval"):
        if old != newest:
            old.unlink()
    return "complete" if log.status == "success" else "unfinished, run again tomorrow"


if __name__ == "__main__":
    name = sys.argv[1]
    status = run(name, log_dir_for(name))
    print(name, "one run:", status)
    if status == "already complete":
        print(name, "five runs:", run(name, log_dir_for(name, PAPER_EPOCHS), PAPER_EPOCHS))

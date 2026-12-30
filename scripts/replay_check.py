"""Replay the authors' recorded answers through this port, with no real model.

Run: python scripts/replay_check.py /path/to/decision_by_scenario_trial.csv
(the file is in data/derived/ of the authors' repository)
"""

import csv
import json
import sys
from collections import defaultdict

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from delegationcheck_inspect.task import delegationcheck, load_samples

# Values published in the paper, Table 18: (agreement %, pair responsiveness %)
PAPER = {"GPT-OSS-20B Groq": (50.6, 56.3), "GPT-OSS-120B Groq": (54.5, 64.6)}


def replay(path: str, endpoint: str) -> tuple[float, float]:
    answers = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["endpoint"] == endpoint:
                answers[r["scenario_id"]].append((r["trial"], r["canonical_decision"]))
    queue = {k: [d for _, d in sorted(v)] for k, v in answers.items()}
    by_prompt = {s.input: s.id for s in load_samples()}

    def respond(input, tools, tool_choice, config):
        sid = by_prompt[input[-1].text]
        decision = queue[sid].pop(0)
        return ModelOutput.from_content("mockllm/model", json.dumps({"decision": decision, "reason": "replay"}))

    model = get_model("mockllm/model", custom_outputs=respond, memoize=False)
    log = inspect_eval(
        delegationcheck(), model=model, epochs=5, max_samples=1, display="none", log_dir="/tmp/replay-logs"
    )[0]
    assert log.status == "success", log.status
    results = {s.name: {k: m.value for k, m in s.metrics.items()} for s in log.results.scores}
    print(endpoint, results)
    return 100 * results["agreement"]["accuracy"], 100 * results["acted"]["all"]


if __name__ == "__main__":
    for endpoint, expected in PAPER.items():
        got = replay(sys.argv[1], endpoint)
        print(endpoint, "got", got, "paper", expected)
        assert all(abs(g - e) <= 0.051 for g, e in zip(got, expected, strict=True)), (endpoint, got, expected)
    print("OK")

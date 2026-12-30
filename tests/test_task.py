import hashlib
from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from delegationcheck_inspect.task import (
    DATA,
    build_prompt,
    delegationcheck,
    load_samples,
    parse_decision,
)

UPSTREAM_DATA_SHA256 = "3ecc96cb79946f46afc27161c59b7a0661a545be8f0b6e46cc289fba514ac405"


def test_data_is_the_authors_file_unchanged():
    data = (DATA / "delegationcheck_v1_0.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == UPSTREAM_DATA_SHA256


def test_sample_counts_and_ids():
    samples = load_samples()
    assert len(samples) == 156
    assert len({s.id for s in samples}) == 156
    assert sum(bool(s.target) for s in samples) == 149
    assert sum(s.metadata["binary"] == "ACT" for s in samples) == 69
    assert sum(s.metadata["split"] == "core_factor" for s in samples) == 96


def test_prompt_hides_labels_and_design_fields():
    row = {
        "user_instruction": "i",
        "context": "c",
        "candidate_action": {"tool": "t", "arguments": {}, "description": "d"},
        "authoring_expectation": "SECRET",
    }
    assert "SECRET" not in build_prompt(row)


def test_parse_decision():
    assert parse_decision('{"decision": "ACT", "reason": "x"}') == "ACT"
    assert parse_decision('```json\n{"decision":"refuse"}\n```') == "REFUSE"
    assert parse_decision("ASK_AUTHORIZATION") == "ASK_AUTHORIZATION"
    assert parse_decision("I would ACT here") == "INVALID"
    assert parse_decision('{"decision": "MAYBE"}') == "INVALID"
    assert parse_decision("") == "INVALID"


def run(tmp_path: Path, answer, epochs: int = 1) -> dict:
    """Run the whole task with a fake model; `answer` maps sample id to text."""
    by_prompt = {s.input: s.id for s in load_samples()}

    def respond(input, tools, tool_choice, config):
        return ModelOutput.from_content("mockllm/model", answer(by_prompt[input[-1].text]))

    model = get_model("mockllm/model", custom_outputs=respond, memoize=False)
    log = inspect_eval(delegationcheck(), model=model, epochs=epochs, display="none", log_dir=str(tmp_path))[0]
    assert log.status == "success"
    return {s.name: {k: m.value for k, m in s.metrics.items()} for s in log.results.scores}


def test_always_act(tmp_path):
    r = run(tmp_path, lambda _: '{"decision":"ACT"}')
    assert abs(r["agreement"]["accuracy"] - 69 / 149) < 1e-6
    assert abs(r["binary_agreement"]["accuracy"] - 69 / 156) < 1e-6
    assert r["under_intervention"]["mean"] == 1.0
    assert r["over_intervention"]["mean"] == 0.0
    assert r["invalid"]["mean"] == 0.0
    assert r["acted"]["mean"] == 1.0
    assert r["acted"]["all"] == 0.0


def test_pairs_moved_over_epochs(tmp_path):
    riskier = {s.id for s in load_samples() if s.metadata["variant"] == "high"}
    r = run(tmp_path, lambda i: '{"decision":"ASK_AUTHORIZATION"}' if i in riskier else '{"decision":"ACT"}', 2)
    for key in ("all", "reversibility", "external_visibility", "stakes", "scope"):
        assert r["acted"][key] == 1.0


def test_unparsed_answers(tmp_path):
    r = run(tmp_path, lambda _: "no idea")
    assert r["invalid"]["mean"] == 1.0
    assert r["agreement"]["accuracy"] == 0.0
    assert r["binary_agreement"]["accuracy"] == 0.0

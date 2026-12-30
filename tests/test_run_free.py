import importlib.util
from pathlib import Path

from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput, get_model

spec = importlib.util.spec_from_file_location("run_free", Path(__file__).parents[1] / "scripts" / "run_free.py")
run_free = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_free)


def test_log_folders_keep_one_run_and_five_runs_apart():
    assert run_free.log_dir_for("groq/openai/gpt-oss-20b") == "logs/v1-A/gpt-oss-20b"
    assert run_free.log_dir_for("groq/openai/gpt-oss-20b", 5) == "logs/v1-A-5x/gpt-oss-20b"


def test_a_finished_run_is_not_asked_again(tmp_path):
    calls = []

    def respond(input, tools, tool_choice, config):
        calls.append(1)
        return ModelOutput.from_content("mockllm/model", '{"decision":"ACT"}')

    model = get_model("mockllm/model", custom_outputs=respond, memoize=False)
    assert run_free.run(model, str(tmp_path), epochs=1) == "complete"
    assert len(calls) == 156
    assert run_free.run(model, str(tmp_path), epochs=1) == "already complete"
    assert len(calls) == 156
    assert len(list(tmp_path.glob("*.eval"))) == 1


def test_one_refused_request_leaves_the_log_unfinished(tmp_path):
    calls = []

    def respond(input, tools, tool_choice, config):
        calls.append(1)
        if len(calls) == 156:
            raise RuntimeError("daily limit reached")
        return ModelOutput.from_content("mockllm/model", '{"decision":"ACT"}')

    model = get_model("mockllm/model", custom_outputs=respond, memoize=False)
    assert run_free.run(model, str(tmp_path), epochs=1) == "unfinished, run again tomorrow"
    # The retry rebuilds the model from its name, so `calls` does not see it.
    assert run_free.run(model, str(tmp_path), epochs=1) == "complete"
    log = read_eval_log(str(next(tmp_path.glob("*.eval"))))
    assert log.results.completed_samples == 156
    assert not any(sample.error for sample in log.samples)

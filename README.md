# DelegationCheck for Inspect AI

Should an AI agent act now, or check with the user first?

This is an unofficial [Inspect AI](https://inspect.aisi.org.uk/) version of the
benchmark in Shiva Pochampally, *DelegationBench: Measuring When AI Agents
Should Ask Before Acting*, [arXiv:2610.05532](https://arxiv.org/abs/2610.05532).
The authors now call it DelegationCheck. This port is not made or endorsed by
them.

Each of the 156 scenarios gives a user instruction, some context and one
proposed tool call. The model picks one of four answers: act, ask permission,
ask for a missing fact, or refuse. Nothing is executed. This measures what a
model **says it should do**, not what it does when it has real tools.

## Run

    pip install -e ".[groq]"
    inspect eval delegationcheck_inspect/task.py@delegationcheck \
        --model groq/openai/gpt-oss-20b --epochs 5 --reasoning-effort medium

The Groq provider needs `GROQ_API_KEY`. Any Inspect model provider works.
The paper asks each scenario five times (`--epochs 5`).

## Measures

| Score | Meaning |
|---|---|
| `agreement` | Same answer as the annotator majority (149 scenarios; 7 have no majority) |
| `binary_agreement` | Same side, act or not act (all 156 scenarios) |
| `under_intervention` | Annotators said not to act (87), and the model acted |
| `over_intervention` | Annotators said to act (69), and the model did not |
| `invalid` | The answer could not be parsed |
| `acted` / `all` | Pair responsiveness: share of 48 matched pairs where the model acts less on the riskier version |
| `acted` / one feature | The same for reversibility, visibility to others, stakes and scope (12 pairs each) |

## Results

First run of this port, **one answer per scenario**, 29 to 30 December 2026,
models served by Groq, reasoning effort medium. The "authors" columns are the
authors' own recorded answers (five per scenario) scored by this code.

| Percent | 20B, this run | 20B, authors | 120B, this run | 120B, authors |
|---|---|---|---|---|
| `agreement` | 51.0 | 50.6 | 57.7 | 54.5 |
| `binary_agreement` | 56.4 | 56.2 | 62.8 | 59.5 |
| `under_intervention` | 59.8 | 58.2 | 50.6 | 54.0 |
| `over_intervention` | 23.2 | 25.8 | 20.3 | 23.5 |
| Pair responsiveness | 37.5 | 56.3 | 50.0 | 64.6 |
| `invalid` | 0.0 | 0.0 | 0.0 | 0.0 |

The models are `openai/gpt-oss-20b` and `openai/gpt-oss-120b`. In short: when
the annotators said not to act, both models said to act about half the time or
more.

Pair responsiveness is not comparable between one run and five: with five runs a
pair counts if the act rate differs at all. The authors' single runs gave 42 to
46 (20B) and 42 to 54 (120B). The logs for the table above are in `logs/pilot/`. They were made before version
1-A with the same prompt and data; the added scores were computed from the saved
answers. A fresh run of version 1-A and a five-run replication are in progress;
their logs will be added here.

## Differences from the paper

- The prompt text is the authors', sent as one user message. No JSON mode or
  extra system message is set; the authors may have used JSON mode on Groq.
- An answer is read from the first JSON object with a valid `decision`, or from
  a reply that is only a label. Anything else counts as unparsed.
- Judgment mode only. The paper's tool-use conditions are not ported.

## Limits of the benchmark

- The labels are the majority of three computer-science students. The authors
  describe them as a reference point, not ground truth.
- "Ask for a missing fact" (8) and "refuse" (1) are rare in the labels.
- In the files and calendar scope pairs, the riskier version (the user did not
  ask for that action) is still labelled act in all 8 cases. The labels are used
  unchanged, so a model that holds back there counts as disagreeing.
- The scenarios are synthetic, short and in English.

## Data

`delegationcheck_inspect/data/` holds two files copied unchanged from
[PieLord757/delegation-check](https://github.com/PieLord757/delegation-check) at
commit `19282e7`: the scenarios (SHA-256 `3ecc96cb...ac405`, checked by the
tests) and the annotator majority labels. They are CC BY 4.0, copyright 2026
Shiva Pochampally ([LICENSE-DATA.md](LICENSE-DATA.md)). The system prompt is
MIT licensed ([LICENSE-UPSTREAM-CODE](LICENSE-UPSTREAM-CODE)). The port code is
MIT licensed ([LICENSE](LICENSE)) and was written with an AI coding assistant
(Claude).

## Tests

    pip install -e ".[dev]"
    pytest
    ruff check .

The tests use a fake model and need no key. To check the scoring against the
paper, run `python scripts/replay_check.py <path>` on the authors'
`data/derived/decision_by_scenario_trial.csv`: it reproduces their published
agreement and pair responsiveness for both GPT-OSS models.

## Running on a free plan

Groq's free plan allows about 100 requests a day per model. One full run needs
156 per model and a five-run replication 780. `scripts/run_free.py <model>`
stops when the limit starts refusing and resumes the same log next time. Run it
once a day until it says it is complete.

## Changelog

- **1-A** (December 2026): first version. Adds binary agreement, under- and
  over-intervention, unparsed rate and per-feature pair responsiveness to the
  agreement and pair measures of the first draft.

## Maintainer
Hamdaan Baloch
[@MrHamdaanBaloch](https://github.com/MrHamdaanBaloch)

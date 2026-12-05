# Frozen instruction and output-format evaluation

The independent suite has 60 cases, with 12 each for instruction following, arithmetic and logic, basic knowledge, strict JSON, and prompted tool arguments. It borrows the checkable-instruction approach from IFEval and the explicit task/rubric approach from lm-evaluation-harness. The repository's results represent this local dataset. [IFEval paper](https://arxiv.org/abs/2311.07911) · [lm-evaluation-harness repository](https://github.com/EleutherAI/lm-evaluation-harness)

The dataset and scoring script were committed before inference. The three compared configurations used llama.cpp b13004 on Windows, the same original Qwen checkpoint, greedy decoding with 96 maximum output tokens, no cache reuse, an identical chat template family, and no constrained decoding. Q8_0 and Q4_K_M were generated locally from the exact F16 GGUF. Tool tasks request a single JSON object with a tool name and complete typed arguments. They measure format and selection only, without tools executing.

The exact checks trim surrounding whitespace. Knowledge permits case and a trailing full stop. JSON and tool items require a whole, parseable JSON value, reject duplicate keys, compare complete structures and preserve type differences such as false versus 0. Extra prose, code fencing and missed type requirements are failures.

| Configuration | Instructions | Math/logic | Knowledge | JSON | Tool format | Exact total |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 4/12 | 1/12 | 7/12 | 1/12 | 0/12 | 13/60 |
| Q8_0 | 4/12 | 1/12 | 6/12 | 1/12 | 0/12 | 12/60 |
| Q4_K_M | 4/12 | 1/12 | 4/12 | 0/12 | 0/12 | 9/60 |

The strict rubric distinguishes usable API output from an answer that includes reasoning or punctuation. F16 itself failed 47 of 60 exact checks. The 4-item F16–Q4 difference is an observation on this suite, not an accuracy estimate for other tasks. The eight v0.1 questions remain historical smoke tests. The raw artifacts store each exact prompt, expected value, generated answer, full API response, and failure classification. [Dataset](../eval/quality-v02.jsonl) · [Raw responses](../evidence/v02/quality/)

Re-run with `python -m scripts.quality_v02 --url http://127.0.0.1:18091 --revision <weight-id> --out runtime/quality.json`. Use the same evaluation checkpoint hash and options for each precision.

The derived Q8_0 SHA-256 is `ca988d48e0bbe0ba50f5435118d54beb36decc2cca477cc1652e988ad7d68422`. The F16 and derived Q4_K_M hashes are recorded in the [original conversion report](experiments.md).

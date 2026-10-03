# Grid-bounded LLM search ablation pilot v1

## Protocol

Breast Cancer: 455 development rows and 114 reserved test rows.
Outer split seed and joint development/search seed were both 42.
Development validation fraction was 20%.

All strategies used the same standard-scaled logistic reference:
C=1.0, max_iter=5000, class_weight=null.
Each strategy had an eight-fit cap, 30-second fit timeout, and
600-second search timeout.

Evolutionary arms used two offspring per parent, two survivors, and
a ten-generation cap. The LLM arm requested qwen2.5:3b locally,
with two actual model calls allowed and a 300-second per-call cap.

LLM proposals were restricted to the same logistic regression grid
available to random search and mutation. Iteration limits, model family,
imputation, and categorical settings remained fixed.

## Measured results

| Strategy | Actual fit evaluations | Best development macro F1 |
|---|---:|---:|
| Random search | 8 | 0.97652219 |
| Mutation-only evolution | 8 | 0.97652219 |
| LLM-guided evolution | 8 | 0.97652219 |

Total fit evaluations: 24.
Actual model calls: 2.
Valid grid responses: 2; provider failures or grid rejections: 0.
Recorded model-call time: 75.333485 seconds.

One response duplicated the reference: standard scaling, C=1.0,
max_iter=5000, class_weight=null.

The other supplied an included candidate: no numeric scaling, C=10.0,
max_iter=5000, class_weight=balanced.

Later failed search-attempt error types: {"LLMCallBudgetExceeded": 3}.
These attempt records must be distinguished from actual provider calls.

The LLM arm added model-call latency without improving the selected
development score in this pilot.

## Limitations

One dataset, one joint seed, and a small fit budget do not establish
strategy superiority or generalization. No reserved test evaluation or
model promotion was performed.

The local model digest and decoding determinism were not established.
Valid proposals may duplicate candidates. This controlled grid ablation
does not evaluate unrestricted pipeline generation or the full adaptive
Supervisor.

## Reproduction and evidence

    python -m scripts.demo_llm_search_ablation --model qwen2.5:3b --timeout 300 --max-llm-calls 2

Local report:
artifacts/evaluations/llm_ablations/197f0542-d829-423d-aaab-bde09da0909f.json

The report preserves full strategy histories and model-call diagnostics.
Finite JSON and exact readback were checked; serialization consistency
does not authenticate execution.

# Improved LLM feedback pilot v1

## Change

Guidance now includes best converged results, recent measured results,
and recent failed evaluations. Feedback records are bounded while their
counts cover the complete cache.

The proposal response schema excludes all previously evaluated pipelines,
current parents, and earlier accepted proposals from the same LLM call.
Python duplicate checks remain active if the provider ignores the schema.
This does not necessarily exclude unevaluated mutation siblings.

## Controlled repeat

The reference pipeline and saved controls match the original pilot.
Dataset: Breast Cancer; joint run seed 42.
Each strategy used eight fits; total actual fits were 24.
The LLM arm made two actual Qwen 2.5 3B calls.

All three strategies again reached best development macro F1 of
0.9765221878224974.

Original recorded model-call time: 75.333485 seconds.
Improved-run recorded model-call time: 143.896688 seconds.
No provider failures or grid rejections occurred in the improved run.

LLM attempt statuses:
{"failed": 1, "proposed": 2}

LLM lineage statuses:
{"included": 2}

Attempt and lineage counts describe different stages: a valid proposed
pipeline can still duplicate another candidate during population assembly.

## Interpretation

The implementation supplies richer evidence and broader novelty constraints,
but this repeat does not demonstrate a better selected validation score.
The higher observed model-call latency is recorded without attributing it
solely to the feedback change; decoding and runtime variability were not
controlled.

This is one dataset and one joint split/search seed. It is not a
statistical comparison or evidence that LLM guidance cannot help.
Reserved test rows were not evaluated, and promotion remained disabled.

## Evidence

Original local report:
artifacts/evaluations/llm_ablations/197f0542-d829-423d-aaab-bde09da0909f.json

Improved local report:
artifacts/evaluations/llm_ablations/dae3a1fd-995a-45d3-9f32-80f09bc2c335.json

The original pilot remains unchanged. Finite JSON and exact readback were
checked by the demo; these checks do not authenticate execution.

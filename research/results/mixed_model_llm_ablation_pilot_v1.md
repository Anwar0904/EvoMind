# Mixed-model LLM ablation pilot v1

## Scope and controls

This pilot compares random search, mutation-only search, and LLM-guided
search over a shared classification grid containing logistic regression
and random forest. The standard grid contains 668 configurations:
20 logistic regression and 648 random forest configurations.

Each strategy starts with the same two reference configurations.
Random search keeps those references first and samples remaining
configurations without replacement. Sampling is over configurations,
not equally over model families.

Dataset: breast_cancer. Joint seeds: 17 and 23.
Each strategy has a cap of 8 fit attempts per case.
The study used 48 fit attempts and 2 provider calls.

Provider: Ollama. Requested model: qwen2.5:3b.
Requested generation settings: temperature=0, seed=17,
num_predict=512, num_ctx=4096. Call timeout: 300 seconds.
Forest random_state is fixed at 42 across cases.
Duplicate policy: unique_features.

Scores below are best search-validation macro F1 scores.
The reserved test set was not used to select these winners.

## Measured results

| Joint seed | Random | Mutation-only | LLM-guided |
|---|---:|---:|---:|
| 17 | 0.9762277951933125 | 0.9762277951933125 | 0.9762277951933125 |
| 23 | 0.9765221878224974 | 0.9881894873458793 | 0.9881894873458793 |

Against random search, LLM-guided search had one win and one tie.
Mean paired difference: 0.005833649761690929.
Sample standard deviation of differences: 0.008250026611117886.

Against mutation-only search, LLM-guided search tied in both cases.
Mean paired difference and sample standard deviation: 0.0.

## Proposal attribution and provider accounting

Both provider calls returned valid grid proposals.
Both proposals were admitted and completed evaluation.
Neither guided winner had an LLM ancestor.

Seed 17: the guided winner was the initial random forest reference.
The Qwen proposal used logistic regression with C=10 and balanced
class weights. Its recorded macro F1 was 0.9409474367293965.

Seed 23: the guided winner originated from mutation and used logistic
regression with C=0.1 and no class weighting.
The Qwen proposal used logistic regression with C=0.01 and balanced
class weights.

Recorded provider-call durations were 57.9000562641304 seconds and
44.34537343401462 seconds, totaling 102.24542969814502 seconds.

Ollama reported prompt_eval_count values of 1464 and 1590 and
eval_count values of 139 for each response.
Both responses reported model qwen2.5:3b and completion reason stop.
These are provider-reported metadata, not independent identity
attestation or invoiced cost measurements.

## Interpretation and limitations

This pilot demonstrates bounded execution over two model families,
evaluated LLM proposals, preserved winner provenance, and recorded
provider usage. It shows no additional score improvement from LLM
guidance over mutation-only search in these two cases.

One dataset, two joint seeds, one local LLM, and a small fit budget
cannot establish reliable superiority, causal benefit, or generalization.
The grid remains restricted, and its family sizes are unequal.
Preprocessing and feature engineering remain limited.
Equal fit caps do not imply equal computation or wall-clock cost.
Hosted-provider performance has not been tested live.

Lineage describes recorded production history; it does not establish
the causal effect of enabling LLM guidance.
Broader, predefined experiments and independent final evaluation
remain necessary.

## Validation and evidence

The full regression suite passed: 902 tests.
git diff --check passed.

Benchmark source: `artifacts/evaluations/multidataset_llm_ablations/1e8cc0bf-9daf-4c52-8424-8f3673b1a656/summary.json`
Benchmark SHA-256: `048f4907576ce746c063700c4ba7b01f17a164f92509ece3c51525d7450b2e50`

Attribution source: `artifacts/evaluations/llm_attribution/ef37e8b5-db30-4cbf-9488-80265663a39e.json`
Attribution SHA-256: `95a18206657c983c3f337ad81ae85c623095e31874b07e84406c35ac735f52d3`

Source artifacts were read without modification.

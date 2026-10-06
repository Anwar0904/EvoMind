# Unseen candidate pool v1

Status: deterministic builder implemented; selector integration pending.

## Purpose and interface

`backend/evolution/candidate_pool.py` provides
`build_unseen_candidate_pool(space, known_pipelines, *, limit=10, random_seed=42)`.
It validates the existing mixed classification grid and excludes supplied
evaluated, failed, and pending configurations before sampling without replacement.
The caller must assemble all known configurations for the current search context.

The builder does not read stores, call providers, fit models, reserve candidates,
or modify the existing proposal/search path. It does not consult test-set results.

Known configurations must match declared grid members. Equivalent numeric JSON
values use `canonical_grid_candidate`; duplicate exclusions count only once.
Malformed configurations or configurations from another grid raise `ValueError`.
They are not silently ignored.

## Output and controls

Each candidate has a `candidate_id` equal to the existing canonical pipeline hash
and an independent `pipeline` copy. Controls and counts accompany the candidates.
`space_sha256` identifies the validated full grid; `excluded_sha256` identifies
the sorted unique exclusion IDs. `pool_sha256` hashes the entire returned payload
except the `pool_sha256` field itself. Hashes identify snapshots, not execution.

The limit is an integer from 1 to 50, with a default of 10. This initial cap bounds
the number of candidates exposed to the future selector, not provider token usage.
The sampling seed is an unsigned 32-bit integer. IDs are sorted before seeded
shuffling. Reproduction requires compatible code/runtime and identical inputs.

Sampling is uniform over configurations, not model families. The current grid
contains more forest configurations than logistic-regression configurations, so
small pools may contain only forests. Family-balanced construction, if introduced,
must be a separate recorded policy. Selector baselines must use identical pools.

`remaining_count` counts all unseen grid members; `selected_count` counts the
returned subset; `omitted_count` accounts for unseen members outside that subset.
A partially depleted grid returns fewer than `limit` candidates. An empty grid
returns `status=exhausted`, zero counts, and an empty list without resetting search.

## Verification and next integration

Run from the repository root:

```bash
python -m unittest discover -s tests -p 'test_candidate_pool.py' -v
```

Ten tests cover bounded membership, canonical exclusions, reproducibility, input
independence, hash consistency, exhaustion, invalid controls, and altered grids.
This establishes builder behavior, not an LLM quality or performance benefit.

Next: a separate selector contract and validated candidate-ID selection.
Before execution, the integration must recheck the current known set, atomically
claim the candidate where concurrency exists, and validate/reserve resource budget.
An invalid selection must remain visible and cannot authorize automatic retries.
Keep frozen development-study artifacts and the existing proposal path unchanged.

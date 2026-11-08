# Matched random candidate-selection control

run_random_candidate_selection_search uses the existing sequential candidate
search engine with a private local random decision backend. No provider client
is accepted, and no model generation or network request is performed.

Use identical search options, datasets, partitions, pool_limit, random_seed,
and fit budgets for the guided and random arms. Match max_selections to the
guided max_calls and selection_timeout_seconds to call_timeout_seconds.
selection_seed independently controls uniform choice among the supplied pool
members. A SHA-256 seed combines this seed, the decision index, and pool hash.

The engine shares pool generation, compact feedback, scheduling, post-selection
admission checks, evolution, selected-candidate fit priority, and stopping rules.
The private engine uses its existing call slots as local decision slots. Public
random results convert those slots into selection_attempts; model_calls remains
zero everywhere. Origins use random_candidate_selection with no genetic parent.
Prompt and response hashes describe local adapter data, not LLM generation.

This has a separate random-candidate-search/1.0 format. Its validator replays
random choices and checks zero provider usage, pool integrity, counter accounting,
and engine history validation. Research record storage accepts both search arms.
The existing guided result format and frozen study remain unchanged.

The first pool is identical when prior states and options match. Later searches
may diverge; matched rules do not imply identical pools in every generation.
Uniform configurations are not uniform model families. The larger random-forest
grid still affects pool composition. Runtime comparisons should retain actual
search duration; no artificial delay simulates LLM overhead.

This is fresh sequential execution, not shared-worker claiming or resume support.
Data provenance and reserved-test isolation belong to the experiment harness.
Offline tests use mocked fits and providers. No quality improvement is claimed.

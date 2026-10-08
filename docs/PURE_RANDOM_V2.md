# Independent pure random baseline for v2

This baseline is separate from the six existing research variants. It does not
change discovery_v2, old protocols, readiness receipts or existing ledgers.
The existing random_selection arm remains an evolutionary hybrid.

The baseline uses the same 720 valid configurations, numeric/categorical
normalization, model builders, seeded stratified CV folds and five family warm
starts. After those shared warm starts, it shuffles every remaining configuration
using a separate seed-derived pure_random RNG stream and evaluates the resulting
permutation in order. Every remaining configuration is equally likely at each
position. Choices never depend on scores, failures, population fitness or LLM
feedback. There are no mutation, crossover, tournament or parent operations.
The baseline is conditional on the matched five-family warm start, not an
unconditional off-the-shelf random search from its first configuration.

build_plan prepares development data fingerprints, controls, software environment,
implementation/code hashes and the full random order without fits or requests.
create_ledger creates an exclusive finite study ledger. execute_reserved uses a
spawned process deadline and permanently reserves all fit caps before execution.
Each attempted CV fold is charged, including failed fits and timeouts. Failures
are never retried; preprocessing/feature selection fit inside training folds.
Complete converged candidates are ranked by mean macro F1, with candidate-ID tie
breaking and sample fold standard deviation. Failed, partial or nonconverged
candidates cannot become winners.

validate_result replays the random order, fold partition, canonical configurations,
summary statistics, winner and fit counts. Both worker and parent validate results.
Timeouts/invalid worker evidence retain full reservations with unknown actual
counts. No automatic retries or refunds occur. Provider-call caps/counts are zero.

Use these opt-in entry points for new baseline plans; this does not add a seventh
arm to old six-variant ledgers automatically. A future comparison protocol must
link this baseline and the six research variants using identical development
partitions, seeds, fit budgets and timeout settings. No comparative study or
held-out evaluation is started by installation. Tests mock every fit and provider.
Determinism is within the recorded compatible code/runtime; identical seeds do
not guarantee identical timings or fitted outcomes across machines or versions.
Hashes check internal consistency, not authenticity of maliciously rewritten
records or proof that recorded training really ran. Keep all ledger files.

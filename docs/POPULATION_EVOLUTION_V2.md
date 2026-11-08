# Steady-state population evolution for discovery v2

The v2 engine maintains an eligible population (default 10) from measured CV
results. It protects the best eligible individual of each represented model
family and fills remaining slots by macro F1. Ties use candidate ID. Failed,
incomplete or nonconverged evaluations cannot become parents.

A tournament of up to three population members selects each parent. At each
ordinary evolutionary step, crossover is attempted with probability 0.5 when
there are two eligible parents. Up to eight proposals are checked locally.
Same-family crossover can combine individual hyperparameters. Across families,
the model and its entire parameter block remain together; preprocessing genes
can come from either parent. The resulting pipeline must belong to the declared
720-member grid and must be unseen.

If crossover does not produce an unseen valid pipeline, mutation changes one
preprocessing or hyperparameter gene within a parent's family. If no usable
parent/neighborhood exists, exploration selects an unseen grid member. Local
proposal attempts perform no fits or provider calls.

Each evaluated record contains parent IDs and a genealogical generation.
Warm starts, exploration, matched-random introductions and accepted LLM entries
have no genetic parents and generation zero. An LLM suggestion is not labeled
as crossover; later evolutionary descendants can trace back to it.

Warm-start, evolution, pool construction and random selection use separate seeded
streams. This prevents a random selection draw from directly advancing the
mutation stream. Arms still diverge after different evaluations; later pools
are not guaranteed identical. All six variants share the same population rules,
folds, search space, accounting and timeout controls.

This is steady-state evolution, with one evaluated insertion at a time. The
lineage generation is ancestry depth, not a synchronized population generation.
The archive retains all evaluations, while the active population is bounded.
Family elitism and crossover are design choices to evaluate, not demonstrated
performance gains. The matched-random arm remains an evolutionary hybrid.

Implementation hashes change. Do not edit or reuse existing frozen plans or
ledgers. Tests use synthetic results/fake providers and small local fits. No live
study is launched by installation; an LLM benefit remains unproven.

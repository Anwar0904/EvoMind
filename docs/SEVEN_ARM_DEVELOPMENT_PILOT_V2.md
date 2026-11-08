# Seven-arm development pilot v2

Preparation saves 15 cases: Iris, Wine and Breast Cancer, each with seeds
17, 23, 29, 31 and 37. Each case uses a stratified 80/20 development/holdout
split and identical development data across seven arms.

The six existing research variants remain unchanged. Pure random is a
separate baseline with five shared warm starts followed by uniform unseen
sampling. Random selection remains an evolutionary hybrid.

Every arm allows 30 fold-fit attempts, three stratified CV folds, a
30-second fold timeout and a 600-second whole-arm deadline. Each of four
LLM arms allows one generation; the other three allow none. Full ceilings
are 3150 fold fits and 60 generations. Metadata requests are separate from
generation counts and consume the same whole-arm time allowance.

Execution order rotates cyclically by case index. With 15 cases and seven
arms, position counts differ by at most one; this is not exact balance.

The saved protocol includes all arm plans, code provenance, preparation
script hash, data fingerprints, order and six planned descriptive paired
comparisons. The feedback/no-feedback contrasts are the direct feedback
ablations. Comparisons against evolution, random selection and pure random
provide contextual baselines; they do not alone isolate feedback's effect.

Holdout data is fingerprinted only. It is never trained on, scored or sent
to a provider by this preparation script. CV scores used for selection are
optimistic estimates and cannot establish independent generalization.

Failures and timeouts must remain visible, without replacement or silent
exclusion. This exploratory pilot uses three small familiar datasets and
five overlapping splits per dataset. Splits are not independent datasets;
no confirmatory significance or general LLM superiority claim is planned.

Run `python -m scripts.prepare_seven_arm_pilot_v2` from a clean committed
checkout with existing verified readiness receipts. It refuses to replace
an existing pilot directory. Interrupted saves can leave a partial directory;
inspect that directory instead of deleting it and automatically retrying.

Preparation creates no execution ledger and starts no network requests,
model fits, holdout evaluation or live study. A separate runner must validate
and bind this saved protocol to execution ledgers before experiments start.

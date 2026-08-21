# Zenodo (A5)

Deposit **this `release/` directory** (not Phase 2 hiring keys, not model shards).

1. Zip: `cd SKILL-Bridge-phase1 && zip -r skill-bridge-phase1-release.zip release -x 'release/.git/*'`
2. https://zenodo.org/deposit/new — upload zip
3. Title: `SKILL-Bridge Phase 1 evaluation release (synthetic 990)`
4. Description: copy `README.md`; state synthetic gold + R1 0.929 > model 0.324
5. License: Apache-2.0 for code; document ESCO for labels
6. Reserve DOI → paste into Paper 1 data-availability

No Zenodo token on this DGX at Phase A start — DOI is filled when the deposit is created.

Do **not** upload `docs/hiring/*_KEY.jsonl` from Phase 2.

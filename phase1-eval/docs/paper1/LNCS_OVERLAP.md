# B5 — LNCS vs Squib overlap (21 Aug 2026)

## Fact on this DGX

Cambridge insert (`reports/CAMBRIDGE_PHASE1_INSERT.md`) and Phase 1 tables (schema 90.0, F1 0.324, R1 0.929, leakage 94.8%) are the **same headline numbers** intended for any LNCS workshop paper that already exists on the laptop.

LNCS source was **not** edited on the DGX in this project. If the LNCS PDF already contains Table A/B + R1 + leakage, then:

## Decision rule (locked)

- **If LNCS is submitted / camera-ready with those tables** → do **not** submit a Cambridge Squib that is the same tables again. Park Paper 1 as arXiv/tech report **or** skip Squib (roadmap D3).
- **If LNCS is not submitted**, or only has an older 55-prompt story → Squib is viable **iff** it adds Phase B analysis:
  1. Error taxonomy (syntax extra-data vs truncation vs optional collapse)
  2. Leakage paradox in **Discussion** (lookup wins *because* of fingerprint overlap, not in spite of it)
  3. Public `release/` + DOI when A4–A5 complete

Phase B **is** the new analysis that would justify a Squib next to LNCS. Without B2–B3 in the Squib PDF, skip Squib.

## Recommendation

Keep LNCS as the archival workshop copy **only if** it is already in flight. Use the taxonomy + paradox as either (a) Squib increment or (b) LNCS camera-ready addendum — **not both** as duplicate publications of the same 990 table.

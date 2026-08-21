# Leakage paradox — Discussion (Phase B3)

**Move this out of Limitations-only.** It is the interpretation of 0.324, not a footnote.

## The paradox

Test skill-set fingerprints match train on **94.8%** (938/990) of rows. Exact/near **input text** overlap is only **15.2%**. So the split is not a copied-prompt leak; it is **ESCO-profile reuse**: the same occupation’s English skill set is the gold for EN, FR, and AR surface forms.

On that split an occupation→skills **lookup (R1)** scores **0.929**. A generative model that “learned the task” still only reaches **0.324**, and even parse_ok rows only **0.339**. High fingerprint overlap therefore does **not** imply the LM memorized the table. It implies the **evaluation is an in-domain ESCO replay**, on which a dictionary is the right prior and the LM is a noisy structured emitter.

## What 0.324 is

An **upper bound on in-domain JSON generation** of ESCO-templated profiles, not reading authentic vacancies, and not beating the ontology.

## What 0.324 is not

- Concept-disjoint / OOD skill extraction  
- Evidence that QLoRA failed because of leakage (R1 uses the same leak and wins)  
- A reason to hide R1  

## One paragraph for Discussion

> Train and test share occupation-level skill sets (94.8% fingerprint overlap) while sharing little surface text (15.2% exact/near). This is the leakage paradox: the split is easy for an ESCO lookup (F1 0.929) and still hard for constrained generation (F1 0.324). We read the gap as **schema-conditioned generation error on a leaky prior**, not as authentic job-ad understanding. Authentic dual-annotated vacancies (Paper 2; EN USAJOBS first) are required before a Cambridge Article claim.

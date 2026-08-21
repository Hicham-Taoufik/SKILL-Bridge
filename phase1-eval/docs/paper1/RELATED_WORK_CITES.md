# Related work — Paper 1 (Phase B4)

Target: **≥15–20 real cites** (not two self-cites). Paste into Squib bibliography. Verify page numbers against PDFs before ScholarOne.

## Structured / JSON generation

1. Willard, B. T., & Louf, R. (2023). Efficient guided generation for large language models. *arXiv:2307.09702*. (Outlines / FSM-guided decoding)
2. Geng, S., Josifoski, M., Peyrard, M., & West, R. (2023). Grammar-constrained decoding for structured NLP tasks without finetuning. *EMNLP*.
3. Beurer-Kellner, L., Fischer, M., & Vechev, M. (2023). Prompting is programming: A query language for large language models. *PLDI*. (LMQL)
4. Poesia, G., et al. (2022). Synchromesh: Reliable code generation from pre-trained language models. *ICLR*.
5. Scholak, T., Schucher, N., & Bahdanau, D. (2021). PICARD: Parsing incrementally for constrained auto-regressive decoding from language models. *EMNLP*.
6. OpenAI (2024). Introducing Structured Outputs in the API. Technical blog / API docs. (JSON schema adherence)
7. Beurer-Kellner, L., Wattenhofer, R., & Vechev, M. (2024). Guiding LLMs the right way: Fast, non-invasive constrained generation. *ICML*.

## PEFT / efficient adaptation (IE-adjacent)

8. Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
9. Dettmers, T., et al. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*.
10. Li, X. L., & Liang, P. (2021). Prefix-tuning: Optimizing continuous prompts for generation. *ACL*.
11. Liu, S., et al. (2024). DoRA: Weight-decomposed low-rank adaptation. *ICML*.

## Information extraction with LMs

12. Lu, Y., et al. (2022). Unified structure generation for universal information extraction. *ACL*. (UIE)
13. Wang, X., et al. (2023). InstructUIE: Multi-task instruction tuning for unified information extraction. *arXiv:2304.08085*.
14. Wadhwa, S., Amir, S., & Wallace, B. (2023). Revisiting relation extraction in the era of large language models. *ACL*.

## Skill extraction / ESCO / vacancies

15. Zhang, M., Jensen, K. N., van der Goot, R., & Plank, B. (2022). SkillSpan: Hard and soft skill extraction from English job postings. *NAACL*.
16. Decorte, J.-J., Van Hautte, J., Demeester, T., & Develder, C. (2021). JobBERT: Understanding job titles through skills. *FEAST @ RecSys* / companion.
17. Bhola, A., Halder, K., Prasad, A., & Kan, M.-Y. (2020). Retrieving skills from job descriptions: A language model based extreme multi-label classification framework. *COLING*.
18. Khaouja, I., Kassou, I., & Ghogho, M. (2021). A survey on skill identification from online job ads: Techniques, definitions, and datasets. *IEEE Access*.
19. European Commission (2024). *ESCO: European Skills, Competences, Qualifications and Occupations* (v1.2.x handbook / data model).
20. Gugnani, A., & Misra, H. (2020). Implicit skills extraction using document embedding and its use in job recommendation. *AAAI (IAAI)*.
21. Sayfullina, L., Malmi, E., & Kannala, J. (2018). Learning representations for soft skill matching. *ICANN*.
22. Clavié, B., & Soulié, G. (2023). Large language models as batteries-included zero-shot ESCO skills matchers. *arXiv:2307.03539*.

## How to use them in 1–2 paragraphs

Constrained decoding (1–6) is the alternative to our SFT-for-JSON approach; we fine-tune instead of compiling a grammar at decode time. LoRA/QLoRA (8–9) is the adaptation method. UIE/InstructUIE (12–13) are the closest IE framing; we emit one ESCO-shaped object, not spans. SkillSpan/JobBERT/ESCO matchers (15–22) extract or rank skills from **authentic** postings; Phase 1 gold is **synthetic ESCO templates**, so those papers motivate Paper 2, not our 0.324.

**Self-cites:** at most the SKILL-Bridge Hub card / this Squib. Do not pad with a second unpublished draft.

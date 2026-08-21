# A4 GitHub — use existing repo

**Canonical remote:** https://github.com/Hicham-Taoufik/SKILL-Bridge.git  

Do **not** create `SKILL-Bridge-phase1-eval`. The Hub model is already `hicham-taoufik/SKILL-Bridge`; keep one GitHub name.

This DGX still has **no `gh` login**, so it cannot push. The GitHub API returns 404 without auth (typical for a **private** repo).

## What to push

Frozen eval pack only: local `SKILL-Bridge-phase1/release/`  
**Not** recruiter keys. **Not** model `.safetensors`.

Recommended layout on that repo: subdirectory **`phase1-eval/`** (does not overwrite an existing root README/weights clone).

On `spark-ebdf` after `gh auth login` (or a PAT with `repo` scope):

```bash
cd /tmp
git clone https://github.com/Hicham-Taoufik/SKILL-Bridge.git
cd SKILL-Bridge
mkdir -p phase1-eval
rsync -a --exclude .git /home/aphelionx1/SKILL-Bridge-phase1/release/ ./phase1-eval/
git add phase1-eval
git status   # confirm no *_KEY.jsonl
git commit -m "Add Phase 1 frozen eval pack (synthetic 990)."
git push
```

Stay **private** until you want the data-availability URL public. Then A5 (Zenodo) can cite the same tree + DOI.

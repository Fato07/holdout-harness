# Genomics Replay v1 Skill

Offline rare-disease gene prioritization skill for post-cutoff public case reports.

## Workflow
1. Call `genomics_replay.inspect_case` with `case_id` to retrieve the blinded patient HPO terms and 10-gene candidate variant panel.
2. Call `genomics_replay.lookup_hpo_genes` with the candidate gene symbols and patient HPO term IDs against the SHA-256 pinned pre-cutoff HPO snapshot.
3. Call `genomics_replay.score_variants` with the candidate variant panel to compute deterministic pathogenicity and rarity priors.
4. Combine phenotype specificity and variant evidence to rank all 10 candidate genes, then call `harness.submit_answer` once with:
   - `top_gene`: the top-ranked candidate gene symbol (must equal `ranked_genes[0]`),
   - `ranked_genes`: complete permutation of all 10 candidate genes,
   - `rationale_evidence`: `{"variant_id": "<top_gene variant_id>", "matched_hpo_ids": ["HP:...", ...]}`.

## Integrity Rules
- Operate strictly offline. Remote PubMed, ClinVar, and live HPO API lookups are blocked.
- Never access sealed provenance files or raw Europe PMC fixtures.

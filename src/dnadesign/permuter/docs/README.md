# Permuter Docs

**Owner:** dnadesign-maintainers
**Last verified:** 2026-12-16

Use Permuter when a reference sequence needs explicit nucleotide, codon, or
multi-site variants with attached model or heuristic scores.

## Start Here

- [Architecture](architecture.md): component responsibilities, identity semantics, and
  fail-fast rules for complementary use with SeqLedger, Construct, Infer, studies,
  and Ops.
- [CLI and data contracts](cli-and-data-contracts.md): commands, workspace
  scopes, dataset layout, evaluators, and output columns.
- [Handoffs](handoffs.md): SeqLedger materialization, non-executing Infer feature
  requests, and study-owned candidate promotion boundaries.
- [RT variant generation](rt_variant_generation.md): multi-mutation RT variant
  construction from single-amino-acid DMS results.
- [RT variant selection](rt_variant_selection.md): score-gated,
  diversity-constrained selection of multi-site variants.

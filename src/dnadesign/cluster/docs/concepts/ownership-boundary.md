## Cluster responsibilities

**Owner:** dnadesign-maintainers
**Last verified:** 2026-12-16

Use this page when you need the package-role decision before choosing a downstream route.

### What cluster owns

- unsupervised clustering over one chosen feature matrix
- UMAP visualization and hue-based exploratory plotting
- unsupervised summaries such as composition, diversity, differential, and numeric analysis
- optional joins of OPAL outputs for exploratory coloring or summarization

### What cluster does not own

- upstream SeqLedger shared-dataset assembly
- construct-based context expansion
- upstream feature generation when the feature column or exported matrix does not yet exist
- supervised label/train/select loops

### Preconditions

- one feature column or exported matrix is already present
- the dataset or file already satisfies any sequence/hue prerequisites for the views you want

### Choose cluster when

- you want exploratory structure before modeling
- you need clustering outputs, UMAPs, or cluster-level summaries
- you want to color exploratory views with OPAL outputs without entering a supervised loop

### Do not stay in cluster when

- the feature column or exported matrix does not exist yet: return to [promoter characterization feature matrix](../../../seqledger/docs/operations/promoter/characterization-feature-matrix.md) or [infer docs](../../../infer/docs/README.md)
- the next task is supervised label/train/select: continue with [SeqLedger dataset with infer-derived X -> OPAL active learning](../../../opal/docs/workflows/seqledger-infer-x-active-learning.md)

### Related docs

- [cluster docs by workflow](../README.md)
- [exploratory clustering workflow](../workflows/exploratory-clustering.md)
- [cluster CLI contracts](../reference/cli-contracts.md)
- [Cluster concepts and terminology](semantic-surface.md)

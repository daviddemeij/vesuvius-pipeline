# Provenance and redistribution

This repository is private. Keep the existing notices with their source files. Review code licenses, models, scan terms, exclusions and prize disclosure obligations before distribution. No blanket license is asserted.

| Component | Origin and local changes |
|---|---|
| GPU WSM | [Villa](https://github.com/ScrollPrize/villa/tree/4aedfb25892acd8f2b662b6e6d50cc845df5335c) at `4aedfb25892acd8f2b662b6e6d50cc845df5335c`, with local normalization, attention, inference, AP97 and Torch compatibility modifications. [Villa notice](vesuvius_unroll/wsm/vendor/VILLA-LICENSE) and [DINOvol notice](vesuvius_unroll/wsm/vendor/DINOVOL-LICENSE). |
| Low-memory CPU WSM | Villa base `583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519`, [PR 3203](https://github.com/ScrollPrize/villa/pull/3203) at `cb1739c32c8e55f85a5c918265bfb3182d6f5a2e` and [PR 3199](https://github.com/ScrollPrize/villa/pull/3199) at `9895860a4dfcbd749785cc1b46444549bd91de51`. Adapted for local loading and one tile at a time. |
| Integer winding solver | Dynamic cut wrappers around Boykov and Kolmogorov MAXFLOW 3.04. [Source notice](vesuvius_unroll/geometry/bk/README.TXT) and [GPL](vesuvius_unroll/geometry/bk/GPL.TXT). PyMaxflow 1.3.2 supplies the reference solver. |
| Reader V5 | [Domenico Russo](https://github.com/DomRusso2/reader-v5/tree/6b9b3d21120c688786dc6e27746963b84d508aae), `6b9b3d21120c688786dc6e27746963b84d508aae`. [MIT notice](vesuvius_unroll/ink/READER-LICENSE). The inference scheduler, scan sampling and assembly are local adaptations. |
| Geometry | Independent implementation informed by [Forrest's public method notes](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/segments/max-unroll-20261226/METHODS.txt). His [PHerc1667 surface](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/) is a scoring reference. No matching claim about private implementation details. |
| Release | [PHerc0846B 846b-20261229](https://github.com/daviddemeij/pherc0846b-unrolled/releases/tag/846b-20261229) supplies the frozen export reference and original surface conventions. [Masked scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0/.zarray) in the Vesuvius Challenge open dataset. |

## Immutable model inputs

The optional PHerc1667 benchmarks use a separate checkout of [SuperOptimizer/max](https://github.com/SuperOptimizer/max/tree/c501e824482c30330e56ce6e73a1e04379f9f332). [The benchmark guide](docs/max.md) records the source revisions and build instructions. The binaries, headers, compiler, checkpoints and tile data remain external.

| File | Source | SHA-256 |
|---|---|---|
| `wsm_v3.pt` | [WSM v3](https://huggingface.co/scrollprize/winding_surface_model_v3/tree/c465422ef757649cbe3e4c9e0c98316129453e71) | `f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9` |
| `wsm_ema.pt` | Historical EMA-only repack accepted for private replay | `87584cb0c5aee205a051f784c213aa3e03e66691fc34f0609822911643fdeeba` |
| `reader-v5.pt` | [Reader V5](https://huggingface.co/domenicor046/reader-v5/tree/187f7bd61d9597a01e5e46740da8bcdc55d49b6c) | `f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826` |

The pinned four-grid schedules, inventory hashes and centerline hashes are in the [846B plan](vesuvius_unroll/scans/plan.json) and [1667 plan](vesuvius_unroll/scans/1667-plan.json). The latter uses [PHerc1667 masked scan level 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2/.zarray). The frozen array digests are in [reference.json](vesuvius_unroll/scans/reference.json). Local research sources included uncommitted changes. The independent Git history here captures the exact port. No checkout of the research application is required.

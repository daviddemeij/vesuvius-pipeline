# Provenance and redistribution

The [MIT license](LICENSE) covers David de Meij’s original code. Keep the following components and data under their own terms. A checkout contains source and small metadata files. Model weights, CT voxels, inferred surfaces and ink predictions are external.

- **WSM** uses an adapted subset of Villa and DINOvol. We use DINOv3-derived rotary embeddings in `dinovol_2/model/rope.py`, covered by the [DINOv3 License Agreement](vesuvius_unroll/wsm/vendor/LICENSES/DINOv3-LICENSE.md). The backbone and two network modules include DINOv2 and dynamic-network-architectures adaptations under [Apache 2.0](vesuvius_unroll/wsm/vendor/LICENSES/Apache-2.0.txt). See [DINOvol’s upstream credits](vesuvius_unroll/wsm/vendor/THIRD_PARTY_NOTICES.md) for attribution and original modifications. Only a subset of the listed files ships here.
- **MAXFLOW** is a separate [GPL-3.0-or-later component](vesuvius_unroll/geometry/bk/graph.h). The winding solver builds a shared library locally from that source and our wrappers. Preserve the GPL terms when distributing the combined solver. PyMaxflow is a Python dependency.
- **Scan data** and [centerlines](vesuvius_unroll/scans/ATTRIBUTION.md) have separate terms, including CC BY-NC 4.0 for the PHerc1667 line. The code license does not grant rights to the data or model weights.

## Sources

The default direct layout solver uses locally installed Eigen headers with `EIGEN_MPL2_ONLY`. The timing run used Eigen 5.0.1. The repository contains no Eigen source or compiled binaries.

| Component | Origin and local changes |
|---|---|
| GPU WSM | [Villa](https://github.com/ScrollPrize/villa/tree/4aedfb25892acd8f2b662b6e6d50cc845df5335c) at `4aedfb25892acd8f2b662b6e6d50cc845df5335c`, with local normalization, attention, inference, AP97 and Torch compatibility modifications. [Villa notice](vesuvius_unroll/wsm/vendor/VILLA-LICENSE) and [DINOvol notice](vesuvius_unroll/wsm/vendor/DINOVOL-LICENSE). |
| Low-memory CPU WSM | Villa base `583a11aa0c5ccdb2b9bc2a772b2a6bb52c100519`, [PR 3203](https://github.com/ScrollPrize/villa/pull/3203) at `cb1739c32c8e55f85a5c918265bfb3182d6f5a2e` and [PR 3199](https://github.com/ScrollPrize/villa/pull/3199) at `9895860a4dfcbd749785cc1b46444549bd91de51`. Adapted for local loading and one tile at a time. |
| Integer winding solver | Dynamic cuts use Boykov and Kolmogorov MAXFLOW 3.04. The bundled GPL sources use 32-bit adjacency indices for 16-byte residual arcs with integer capacities. [Source notice](vesuvius_unroll/geometry/bk/README.TXT) and [GPL](vesuvius_unroll/geometry/bk/GPL.TXT). PyMaxflow 1.3.2 supplies the reference solver. |
| Reader V5 | [Domenico Russo](https://github.com/DomRusso2/reader-v5/tree/6b9b3d21120c688786dc6e27746963b84d508aae), `6b9b3d21120c688786dc6e27746963b84d508aae`. [MIT notice](vesuvius_unroll/ink/READER-LICENSE). The inference scheduler, scan sampling and assembly are local adaptations. |
| Geometry | Independent implementation informed by [Forrest's public method notes](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/segments/max-unroll-20261226/METHODS.txt). His [PHerc1667 surface](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/) is a scoring reference. The symmetric distortion penalty and crease handling draw on [flatxyz](https://github.com/BeckettPorter/flatxyz). The C++ implementation is local and requires no flatxyz binary or source. |
| Release | [PHerc0846B 846b-20261229](https://github.com/daviddemeij/pherc0846b-unrolled/releases/tag/846b-20261229) supplies the frozen export reference and original surface conventions. [Masked scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0/.zarray) in the Vesuvius Challenge open dataset. |

## Immutable model inputs

The optional PHerc1667 benchmarks use a separate checkout of [SuperOptimizer/max](https://github.com/SuperOptimizer/max/tree/c501e824482c30330e56ce6e73a1e04379f9f332). [The benchmark guide](docs/max.md) records the source revisions and build instructions. The binaries, headers, compiler, checkpoints and tile data remain external.

| File | Source | SHA-256 |
|---|---|---|
| `wsm_v3.pt` | [WSM v3](https://huggingface.co/scrollprize/winding_surface_model_v3/tree/c465422ef757649cbe3e4c9e0c98316129453e71) | `f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9` |
| `wsm_ema.pt` | Historical EMA-only repack used for replay | `87584cb0c5aee205a051f784c213aa3e03e66691fc34f0609822911643fdeeba` |
| `reader-v5.pt` | [Reader V5](https://huggingface.co/domenicor046/reader-v5/tree/187f7bd61d9597a01e5e46740da8bcdc55d49b6c) | `f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826` |

The pinned four-grid schedules, inventory hashes and centerline hashes are in the [846B plan](vesuvius_unroll/scans/plan.json) and [1667 plan](vesuvius_unroll/scans/1667-plan.json). The latter uses [PHerc1667 masked scan level 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2/.zarray). The frozen array digests are in [reference.json](vesuvius_unroll/scans/reference.json). The pipeline runs from this repository alone.

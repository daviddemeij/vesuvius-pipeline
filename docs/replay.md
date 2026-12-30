# Replaying saved work

A fresh installation can run offline against private graph packets. The packets and tuning outputs stay outside Git. Set each uppercase path in the commands below to a local directory.

## PHerc0846B

`COMPACT` contains the production `index.json`, 44 `part*.bin` files and `solutions.bin`. The index hash is `4df530fe588d6c7c768c05945a3252720c0807057d74159e08241b515af45882`. Its packet digests protect filenames, uncompressed graph digests and the source identity. The decoder only accepts known members. It never extracts arbitrary paths.

```sh
vesuvius-unroll restore --compact "$COMPACT" --read-packets --work runs/replay
vesuvius-unroll verify --stage build --work runs/replay
vesuvius-unroll unroll --work runs/replay
vesuvius-unroll verify --stage solve --work runs/replay
```

Keep the packet directory in place when using `--read-packets`. Omit that flag to expand the graph onto disk. Continue a restored workspace with `unroll`, `render` and optionally `ink`. The current fit is written to `surface/layout/` and checked against its parent during `unroll`.

By default all 23 slabs are solved from scratch. Add `--reuse-slabs` to `restore` in a new workspace for faster iterations on alignment, flattening or export. Every cached slab must have the same weighted graph identity as the assembled graph before reuse. `restore` accepts one private archive format. The CT path in the README is independent of it.

### Historical release checks

For the original layout, add `--legacy` to `restore` in a fresh workspace. This keeps the original solver, grid coordinates and root-level output paths. Only this recipe supports `verify --stage flatten`, `render` or `ink` against the published fingerprints. Even under this recipe a fresh fit can differ from the historical surface. See the [original measurements](results.md).

To export saved geometry, put the original `layout/` directory under a separate work directory, including `layout.json`, the 50 position chunks, `attachments/` and `strain/` with their receipts. Preserve `ct.json` and `ct-*.npz` to avoid rereading CT. Run `render` and `verify --stage render`. The current CLI binds the layout and correction checksums on first use. Move to a fresh work directory after any input change.

### What the checks prove

* `verify --stage plan` regenerates the schedule and checks centerline and sparse inventory hashes.
* `predict` verification checks the WSM checkpoint, all 299,136 decisions, the exact active set, AP97 checksums and receipt order. Retired files are covered by the original checksums, subject to the rolling checkpoint. A restored graph cannot pass as a fresh capture.
* `build` compares the 436 planes to the production graph. `solve` checks raw array bytes for aligned, tangent, two local passes and all three final outputs.
* `flatten` checks the native map, overlap recovery and strain arrays. `render` compares the five-depth CT, native archive and all corrected TIFF pixels. Compression and ZIP dates may change.
* `ink` checks windows, support and the production compressed payload digests across 51 bands. Recompression or GPU numerical differences can fail this strict test. Compare raw arrays separately before interpreting such a failure.

`verify` with no `--stage` requires the whole chain through rendering. Add `--ink` to include Reader. `--stage` checks one boundary only. An archived input or successful export alone cannot certify the preceding stages.

For a matched grid, measure actual disagreement in the native coordinate frame with

```sh
python -m vesuvius_unroll.benchmark.drift "$ORIGINAL_LAYOUT" runs/replay/layout --out runs/drift.json
```

To resample one frozen production Reader window from the public scan, install `.[cpu]` and supply the original probe containing pins, the sampled CT, normalization and linear model response.

```sh
python -m vesuvius_unroll.benchmark.probe --probe "$PROBE" --reader models/reader-v5.pt --out runs/probe.json
```

## Historical PHerc1667 comparison

The commands below reproduce the earlier baseline study. For the current four-grid pipeline use [the run guide](run.md#reconstruct-pherc1667) and the [surface audit](performance.md#check-a-surface).

`TRACE` contains `compact/` with its index and 29 packets, `plan/{plan,curve}.json` and `bands/complete.json`. The independent [Forrest reference](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/) requires `unroll.map.00` and `wall.npz` under `FORREST`. The reference is used only for scoring. Preserve the [exclusion list](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/never-train.tsv) and do not train on this benchmark.

```sh
python -m vesuvius_unroll.benchmark.replay "$TRACE" --work runs/1667 --ordered
python -m vesuvius_unroll.benchmark.compare "$FORREST" --out runs/forrest.json
python -m vesuvius_unroll.benchmark.compare "$FORREST" --layout runs/1667/layout --out runs/default.json
python -m vesuvius_unroll.benchmark.compare "$FORREST" --layout runs/1667/ordered --out runs/ordered.json
```

The replay recomputes 15 slabs and the global turns once. `layout/` uses the 846B release settings. `ordered/` uses the same turns with a weaker pull toward the starting map, 800 iterations, 10 cycles, adaptive footprints, a two-direction support check and bounded depth correction. The displacement limit is 2.5 scan voxels. This alternative stays opt-in and separate from the released 846B recipe.

## Coordinate conventions

PHerc0846B uses masked scan `20250804142305` at level 0, 9.362 µm. PHerc1667 uses level 2, 9.596 µm. Maps store ZYX. Decode measured positions as `zyx / 4 + 0.5` in scan indices. The sentinel 65535 is absent. One map step spans eight scan voxels. The internal map rows increase along scan Z. The display reverses rows. Each 4,097-column TifXYZ strip overlaps the next by one column, with a shorter final strip.

Native grade 3 is measured with clean neighboring constraints, 2 is other measured geometry, 1 is interpolation and 0 is absent. The regular scores use grades 2 and 3 with no conflict. The export keeps tentative recovery identifiable. In the quality TIFF the low bits encode status, bit 2 signals a stricter conflict and bit 3 marks an unusually long adjacent edge. The overview samples five depths on the native surface. Reader samples 21 layers from +7.5 to −7.5 voxels along the normal in 0.75-voxel steps, and reverses the input columns for inference before restoring output orientation. Raw linear probabilities retain −1 for unsupported pixels.

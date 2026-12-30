# Run the pipeline

Start with the [offline install](../README.md#install). Set aside a separate workspace for each scan and configuration.

## CUDA setup

Use a Linux CUDA 12 host with BF16 support. The historical fast path targeted the RTX 4090, PyTorch 2.5.1+cu124 and a local CUDA compiler. Install a PyTorch build compatible with the host first. For that specific stack use the commands below.

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install '.[wsm,ink]'
vesuvius-unroll models --ink
```

## Reconstruct PHerc0846B

```sh
vesuvius-unroll run --ink --work runs/846b
vesuvius-unroll verify --ink --work runs/846b
```

The `models` command downloads pinned public weights and checks SHA-256. Drop `--ink` throughout to stop at the flat CT and surfaces. Nothing provisions cloud compute. **Plan for a large job.** One full WSM pass reads about 219 GB of sparse CT. The overview and Reader each read the scan again. Prefer a local level-0 store on repeated runs. Give `--ct /path/to/scan.zarr/0` to each stage that reads CT. Otherwise chunks stream from public S3 with validation.

For an initial check, use a separate directory and `vesuvius-unroll predict --work runs/pilot --limit 512`. A pilot is deliberately ineligible for a full solve. On a Mac, install `.[wsm]` and use `--device cpu --limit 23` for a low-memory test of the first nonempty tile. CPU float32 and GPU BF16 fields can differ.

## Reconstruct PHerc1667

Keep Forrest’s [held-out regions](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/data/holdout-1667.tsv) out of training. This run uses the scan for inference and geometry evaluation only.

Use the same CUDA install and pinned weights above. The scan is [PHerc1667, level 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2/.zarray). The pipeline regenerates 53,214 candidate windows and evaluates all 45,123 nonempty ones. The ordered fit is specific to this scroll.

```sh
vesuvius-unroll models --ink
vesuvius-unroll run --scroll PHerc1667 --work runs/1667 --cache chunks --ink
vesuvius-unroll verify --scroll PHerc1667 --work runs/1667 --ink
```

The cache stores 37.54 GB of verified CT chunks at `chunks/PHerc1667/`. Reuse it as a read-only input with `--ct chunks/PHerc1667` after streaming finishes. Use a separate work directory per reconstruction. All exported coordinates are in **level-2 voxels** at 9.596 µm. In the native packed arrays, scan index equals the stored integer divided by four plus 0.5. TifXYZ stores unpacked indices. The flat overview increases upward in scan Z, while Reader bands store rows in increasing scan Z. In the uncropped Reader mosaic the first 48 pixels are padding before the layout origin on both axes. Each layout cell spans eight Reader pixels.

For both scans, verification checks the WSM receipt chain and exact active set, graph and turn consistency, parent and final surface hashes, CT tiles and exported strip checksums and optional Reader coverage. It recomputes the window schedule and checks every linear probability band. Cross-device numerical agreement is a separate measurement. For PHerc1667 use `python -m vesuvius_unroll.benchmark.overlap OLD/surface/layout NEW/surface/layout --out agreement.json` for bidirectional distances in the CT frame.

## Split work across machines

| Command | Input | Result |
|---|---|---|
| `stream` | CT + WSM | Interleaved GPU prediction, CPU voting and provisional slab solves. Retires consumed phase fields. |
| `unroll` | Graph + plan | Aligned turns, initial layout and a distortion-corrected surface. |
| `render` | Layout + CT | `surface/export/ct.tif`, `surface-native.zip`, overlapping TifXYZ strips and quality masks. |
| `ink` | Layout + CT + Reader | `surface/reader/band-*.npz`. Raw linear FP16 probabilities with −1 outside support, plus reduced central-plane CT. |
| `verify` | Generated artifacts | Checks the fresh run from capture through export and optional ink. |

Run these commands in order and pass the workspace root to `--work` each time. Use the same `--scroll` on every machine. Keep `pipeline.json` with the workspace so the solver and layout stay consistent. The default uses up to eight parallel slab solves for PHerc1667 and five for PHerc0846B. Set `--solve-workers` to reduce concurrency. OpenMP uses up to five threads by default and respects `OMP_NUM_THREADS`.

* After `stream`, transfer `pipeline.json`, `plan/`, `bands/`, `capture/` and `early/`. Missing early results are recomputed. Use `solve` and `flatten` to split `unroll` into two steps.
* For `render` or `ink`, transfer `pipeline.json`, `plan/`, `layout/` and the complete `surface/`. The original fit in `layout/` is retained to verify the final coordinates in `surface/layout/`. Both CT and ink use that final map. Pixel indices from an older fit cannot be reused directly.
* For a full `verify`, keep the entire workspace, including capture, graph and turns. Keep `logs/` for timings. A replay starting at the graph has separate [verification instructions](replay.md).

`run` performs the combined workflow. The full-volume workflow uses one GPU worker plus CPU workers. Budget at least 64 GiB of host RAM and generous local scratch space for a first deployment. These are planning estimates, not measured minimums. Use `--slab-workers 0` to defer solving on a constrained host. Standalone `predict` retains the fields on disk and can require hundreds of GB. Use `stream` for a rolling run.

The GPU fast paths check the first full batch against same-device eager output. `--backend auto` falls back when calibration fails. That check covers one batch. Use the strict reference checks before claiming numerical parity.

On a Tesla T4 the WSM worker uses FP16 and batches of two. Native BF16 GPUs use batches of four. Receipts record the device, precision, batch size and engine. A T4 was much slower in the paired PHerc1667 crop and changes some predictions. Use the same hardware and software on all stages of a repeatability test where possible. If you resume across devices, check the join with `python -m vesuvius_unroll.benchmark.overlap OLD/surface/layout NEW/surface/layout --join Z --out agreement.json`, with Z in level-2 scan voxels.

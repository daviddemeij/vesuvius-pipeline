# Vesuvius Pipeline

Private research code for unrolling **PHerc0846B**. Start with the masked CT and a known centerline, or resume from a saved graph. PHerc1667 is a second, offline geometry benchmark.

```text
Masked CT → four shifted WSM grids → winding graph → sheet layout
  GPU           CUDA / BF16         CPU / C++       CPU / C++
                                                      ├─ 3D surfaces + flat CT
                                                      └─ Reader V5 → ink probabilities
```

[Measured results and limits](docs/results.md) · [Replaying saved work](docs/replay.md) · [Source and model pins](THIRD_PARTY.md)

The saved 846B graph reproduces all seven turn-solver checkpoints. Re-exporting the original layout reproduces every published native and TIFF array. A fresh Mac layout has small but measurable differences. A complete new GPU run has not been validated.

## Install

Use a writable Python 3.11 virtual environment and a C++17 compiler. Native modules build on first use. Linux needs OpenMP. Apple Silicon needs Xcode Command Line Tools and Homebrew `libomp` in `/opt/homebrew`. Use a fresh environment when moving between machines.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
vesuvius-unroll plan --work runs/846b
```

This regenerates and checks the four grids offline. The repository bundles the sparse CT inventory and centerline. It contains no scan intensities, model weights, secrets or user annotations.

## Reconstruct 846B from CT

Use a Linux CUDA 12 host with BF16 support. The historical fast path targeted the RTX 4090, PyTorch 2.5.1+cu124 and a local CUDA compiler. Install a PyTorch build compatible with the host first. For that specific stack use the commands below.

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install '.[wsm,ink]'
vesuvius-unroll models --ink
vesuvius-unroll run --ink --work runs/846b
vesuvius-unroll verify --ink --work runs/846b
```

The `models` command downloads pinned public weights and checks SHA-256. Drop `--ink` throughout to stop at the flat CT and surfaces. Nothing provisions cloud compute. **Plan for a large job.** One full WSM pass reads about 219 GB of sparse CT. The overview and Reader each read the scan again. Prefer a local level-0 store on repeated runs. Give `--ct /path/to/scan.zarr/0` to each stage that reads CT. Otherwise chunks stream from public S3 with validation.

For an initial check, use a separate directory and `vesuvius-unroll predict --work runs/pilot --limit 512`. A pilot is deliberately ineligible for a full solve. On a Mac, install `.[wsm]` and use `--device cpu --limit 23` for a low-memory test of the first nonempty tile. CPU float32 and GPU BF16 fields can differ.

## Split work across machines

| Command | Input | Result |
|---|---|---|
| `stream` | CT + WSM | Interleaved GPU prediction, CPU voting and provisional slab solves. Retires consumed phase fields. |
| `unroll` | Graph + plan | Globally aligned turns, native geometry, conflict flags and strain correction. |
| `render` | Layout + CT | `export/ct.tif`, `surface-native.zip`, 25 overlapping TifXYZ strips and quality masks. |
| `ink` | Layout + CT + Reader | `reader/band-*.npz`. Raw linear FP16 probabilities with −1 outside support, plus reduced central-plane CT. |
| `verify` | Generated artifacts | Strict comparison with the frozen 846B reference. Any missing or mismatched stage fails. |

Run these commands in order with the same `--work` path. For a transfer after `stream`, copy `plan/`, `bands/`, `capture/` and `early/`. For Reader or rendering, copy the complete `layout/` and `plan/`. Keep `logs/` for timings. A missing `early/` triggers fresh slab solves. `solve` and `flatten` split `unroll` into its two parts.

`run` performs the combined workflow. The full-volume workflow uses one GPU worker plus CPU workers. Budget at least 64 GiB of host RAM and generous local scratch space for a first deployment. These are planning estimates, not measured minimums. Use `--slab-workers 0` to defer solving on a constrained host. Standalone `predict` retains the fields on disk and can require hundreds of GB. Use `stream` for a rolling run.

The GPU fast paths check the first full batch against same-device eager output. `--backend auto` falls back when calibration fails. That check covers one batch. Use the strict reference checks before claiming numerical parity.

## Development

```sh
python -m unittest discover -s tests
```

The offline suite exercises the scan plan, sparse reads, AP97, receipt validation, compact graph integrity, dynamic min-cut, geometry metrics and Reader output handling. See [the benchmark guide](docs/replay.md) for the full-data checks.

Keep results private. Geometry and ink remain separate. The pipeline does not use ink to select surfaces, identify text or qualify a prize submission.

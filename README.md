# Vesuvius Pipeline

Unroll a Herculaneum scroll from masked CT into a flat image and a 3D surface. Optionally run Reader V5 on the surface to produce an ink probability map. The two supported scans are **PHerc0846B** and **PHerc1667**.

[Browse the 846B result](https://daviddemeij.github.io/pherc0846b-unrolled/) · [Run the pipeline](docs/run.md) · [Results and limitations](docs/results.md) · [Benchmarks against Forrest’s max](docs/max.md)

## How it works

| Step | Where | What comes out |
|---|---|---|
| 1. Predict winding with [WSM v3](vesuvius_unroll/wsm) on four shifted grids | GPU | Local estimates of where the papyrus sheets lie |
| 2. [Combine overlapping predictions](vesuvius_unroll/geometry/build.py) as each band finishes | CPU | A graph of small surface patches and their relative turns |
| 3. [Solve the turns](vesuvius_unroll/geometry/solve.py) and [flatten the sheet](vesuvius_unroll/geometry/layout.py) | CPU | A map from flat coordinates back to the scan |
| 4. [Sample and export](vesuvius_unroll/export.py) | GPU + CPU | Flat CT, native surface, TifXYZ strips and quality masks |
| 5. [Read ink](vesuvius_unroll/ink) on the frozen surface, optional | GPU | Unthresholded Reader V5 probabilities with a separate value for missing support |

The code uses a known centerline for each scroll. Gaps, folds and turn errors remain possible. Ink predictions never guide the surface fit and need human interpretation.

## Install

Use a writable Python 3.11 virtual environment and a C++17 compiler. Native modules build on first use. Linux needs OpenMP. Apple Silicon needs Xcode Command Line Tools and Homebrew `libomp` in `/opt/homebrew`. Use a fresh environment when moving between machines.

```sh
git clone https://github.com/daviddemeij/vesuvius-pipeline.git
cd vesuvius-pipeline
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
vesuvius-unroll plan --scroll PHerc1667 --work runs/1667
```

This regenerates and checks the four grids offline. The repository bundles the sparse CT inventory and centerline. It contains no scan intensities, model weights, secrets or user annotations.

## Run a scroll

After [installing the CUDA dependencies](docs/run.md#cuda-setup), the smaller supported scan is PHerc1667. Its CT cache alone needs about **38 GB**. The full job also needs working storage for the graph, surfaces and ink. The commands below download public weights and scan chunks. They never rent compute.

```sh
vesuvius-unroll models --ink
vesuvius-unroll run --scroll PHerc1667 --work runs/1667 --cache chunks --ink
vesuvius-unroll verify --scroll PHerc1667 --work runs/1667 --ink
```

Omit `--ink` from all three commands to stop at the flat CT and surfaces. See the [run guide](docs/run.md) for a small pilot, PHerc0846B, CPU and GPU handoffs, disk estimates and output conventions. [Replay instructions](docs/replay.md) cover existing intermediate artifacts.

## What we have checked

- **PHerc0846B** — the saved graph reproduces all seven turn checkpoints. Exporting the saved layout reproduces the [released arrays](https://github.com/daviddemeij/pherc0846b-unrolled/releases/tag/846b-20261229). Fitting a fresh layout can change the surface.
- **PHerc1667** — we rebuilt the surface from a saved four-grid graph and compared it with [Forrest’s public reconstruction](docs/results.md). Different geometric checks favor different surfaces. The [stage timings](docs/max.md) use several machines and exclude setup and transfers.

Run `python -m unittest discover -s tests` for the offline tests.

## Credits and licensing

The pipeline builds on [Villa](https://github.com/ScrollPrize/villa), [Reader V5](https://github.com/DomRusso2/reader-v5) and the unrolling approach shared by [Forrest](https://github.com/SuperOptimizer/max). Thanks to the Vesuvius Challenge community for the scans, models and reference surfaces.

[MIT](LICENSE) covers our original code. The [GPL solver](vesuvius_unroll/geometry/bk/README.TXT), [third-party sources and models](THIRD_PARTY.md) and [scan metadata and centerlines](vesuvius_unroll/scans/ATTRIBUTION.md) retain separate terms. No scan intensities, model weights, ink maps or text readings are bundled.

# Vesuvius Pipeline

Unroll a Herculaneum scroll from masked CT into a flat image and a 3D surface. Optionally run Reader V5 on the surface to produce an ink probability map. The two supported scans are **PHerc0846B** and **PHerc1667**.

[Browse the original 846B viewer](https://daviddemeij.github.io/pherc0846b-unrolled/) · [Run the pipeline](docs/run.md) · [Performance and quality](docs/performance.md) · [Replay saved work](docs/replay.md)

## How it works

| Step | Where | What comes out |
|---|---|---|
| 1. Predict winding with [WSM v3](vesuvius_unroll/wsm) on four shifted grids | GPU | Local estimates of where the papyrus sheets lie |
| 2. [Combine overlapping predictions](vesuvius_unroll/geometry/build.py) as each band finishes | CPU | A graph of small surface patches and their relative turns |
| 3. [Solve the turns](vesuvius_unroll/geometry/solve.py) on the full graph | CPU | An integer winding for each patch |
| 4. [Fit the sheet](vesuvius_unroll/geometry/layout.py) and [reduce local stretch](vesuvius_unroll/geometry/regrid.py) | CPU | A map from flat coordinates back to the scan |
| 5. [Sample and export](vesuvius_unroll/export.py) | CPU | Flat CT, native surface, TifXYZ strips and quality masks |
| 6. [Read ink](vesuvius_unroll/ink) on the frozen surface, optional | GPU | Unthresholded Reader V5 probabilities with a separate value for missing support |

New runs use four shifted grids, a coarse start followed by an unrestricted graph cut, a sparse direct fit tuned for each scan and a symmetric distortion correction. These settings apply automatically. The code uses a known centerline for each scroll. Gaps, folds and turn errors remain possible. Ink predictions never guide the surface fit and need human interpretation.

## Install

Use a writable Python 3.11 virtual environment and a C++17 compiler. Native modules build on first use. Install OpenMP and Eigen headers. On Debian or Ubuntu use `sudo apt install g++ libeigen3-dev`. On Apple Silicon use Xcode Command Line Tools and `brew install libomp eigen` under `/opt/homebrew`. For a custom Eigen installation, set `EIGEN3_INCLUDE_DIR` to the absolute path containing `Eigen/SparseCholesky`. Use a fresh environment when moving between machines.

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

## Where to find the results

Open `runs/1667/surface/export/ct.tif` for the flat CT. The same directory holds the native archive, TifXYZ strips and quality masks. With `--ink`, the raw probability bands are in `runs/1667/surface/reader/`. Pass the top-level workspace to every command.

The [whole-scroll comparison](docs/performance.md) covers both supported scans, including where Forrest’s Max still performs better. The linked 846B viewer uses an earlier fit. Existing workspaces keep their original coordinates. Start a fresh workspace for the new fit.

Run `python -m unittest discover -s tests` for the offline tests.

## Credits and licensing

The pipeline builds on [Villa](https://github.com/ScrollPrize/villa), [Reader V5](https://github.com/DomRusso2/reader-v5) and the unrolling approach shared by [Forrest](https://github.com/SuperOptimizer/max). Thanks to the Vesuvius Challenge community for the scans, models and reference surfaces.

[MIT](LICENSE) covers our original code. The [GPL solver](vesuvius_unroll/geometry/bk/README.TXT), [third-party sources and models](THIRD_PARTY.md) and [scan metadata and centerlines](vesuvius_unroll/scans/ATTRIBUTION.md) retain separate terms. No scan intensities, model weights, ink maps or text readings are bundled.

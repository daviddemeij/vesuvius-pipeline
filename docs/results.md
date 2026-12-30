# Reproduction results

> These measurements describe the original pipeline. See [current defaults and whole-scroll results](performance.md) for the faster solver and final surface fit.

29 December 2026 · Apple M5, 32 GB · CPU geometry in an isolated Python 3.11 environment. No new GPU allocation. Reference digests and raw measurement summaries are in [evidence](evidence/). Elapsed times include competing work on the Mac. The commands in [the replay guide](replay.md) separate stored inputs from new computation.

For the paired slab timings and geometry diagnostics, see the [comparison with Forrest’s max](max.md).

## Does the 846B recipe transfer to PHerc1667?

The standalone solver rebuilt 15 slab solutions from the full cached WSM graph with 2,550,986 patches and 10,494,416 links. It then fit the same turns twice. No reference coordinates or ink went into either solve. The ordered settings had already been selected on 1667. This is a repeatability test on a development scroll.

| Geometry metric | Forrest 20261227 | Our 846B settings | Our 1667 settings |
|---|---:|---:|---:|
| Regular area, cm² ↑ | 1,102.40 | 1,101.88 | **1,115.90** |
| Continuous horizontal runs, 3.68 mm ↑ | 83.11% | 82.19% | **83.32%** |
| Continuous vertical runs, 3.68 mm ↑ | 75.92% | 76.98% | **78.41%** |
| Edges longer than twice nominal ↓ | 0.4172% | **0.0144%** | 0.0171% |
| Distant sheet positions within 6 voxels ↓ | 0.2700% | 0.8032% | **0.1853%** |
| Distant sheet positions within 10 voxels ↓ | **14.26%** | 18.57% | 19.08% |
| Distinct occupied 16-voxel cubes | **4,977,937** | 4,791,257 | 4,841,216 |
| Median horizontal scale error ↓ | **1.83%** | 2.33% | 2.23% |
| Median vertical scale error ↓ | 3.51% | 2.55% | **2.02%** |

**Interpretation.** The 1667 fit improves all five original checks relative to Forrest, including the six-voxel test when evaluated exhaustively. The horizontal advantage is only 0.21 percentage points. At ten voxels the proximity ranking reverses. Our fit occupies 2.75% fewer distinct cubes than Forrest's. Larger regular area can also result from stretch, duplicate material or fewer holes. Neither surface provides ground truth for physical layer identity or readable text.

Of 964,846 eligible points sampled on Forrest's map, 95.20% have a neighbor within six voxels on our 1667 fit. Among 766,300 trusted points, 98.59% match. In reverse, 95.14% of sampled regular positions have such a neighbor on Forrest's map. The original, separately preserved local 1667 fit measured 1,115.81 cm². The new port produced the 1,115.90 cm² result above.

**Timing.** Restoring the graph took 1.7 seconds. Solving took 83.9 seconds. Standard flattening took 87.2 seconds. The alternative took 232.5 seconds from the same turns. A reconstruction that runs only the ordered fit would spend roughly 5m 18s on these measured components. The command with `--ordered` evaluates both fits. These times exclude WSM, scoring, CT rendering and ink.

### Score definitions

Only measured, unambiguous positions count. A regular quad has all four edges strictly between four and sixteen scan voxels and consistent triangle orientations. Sum its two triangle areas at 9.596 µm. Long edges are counted on fully observed quads with the same weighting for all methods. Runs require 48 consecutive valid steps in the positive direction, divided by all measured starts. Proximity counts every measured point with a neighbor at least 48 grid steps away in the map and within the stated straight-line scan distance. Each endpoint can count. Occupancy rounds points into distinct 3D scan cubes. Scale error uses the larger of stretch and its reciprocal over 12 valid steps, minus one.

## PHerc0846B

The target is the public [846b-20261229 release](https://github.com/daviddemeij/pherc0846b-unrolled/releases/tag/846b-20261229), with the original crossing weight and axial fit. Keep the 1667 alternative separate until it is evaluated on 846B landmarks.

| Starting point | New work | Result |
|---|---|---|
| Pinned sparse inventory and centerline | Regenerated four shifted grids | Exact plan and all 299,136 candidates. Production had 262,343 active tiles. |
| Public CT, one very sparse WSM tile | CPU low-memory forward pass | 160 s, 132 foreground cells match. Mean absolute phase difference 0.1543 and band difference 0.856 on those cells against stored GPU output. Insufficient for a parity claim. |
| 1,183 original AP97 fields | Rolling graph builder through depth 320 | 20 of 20 planes byte-identical. Only the final two planes in this short prefix contain nodes. |
| Full compact graph | Verified 436 planes | 20,265,585 patches, 81,251,709 links and 286,296,807 samples. |
| Full graph, no saved solves | Recomputed 23 slabs with up to four workers | 21m 42s elapsed. All graph IDs, turn arrays and connected-component arrays agree exactly. |
| Full graph and historical slab solutions | Recomputed alignment, tangent proposals, dynamic local cuts and grades | 232.8 s. All seven solver checkpoints identical. Normalized weighted residual 0.0280647541. |
| Full graph and the 23 new slab solutions | Repeated alignment and global refinement in a fresh installation from GitHub | 169.3 s. All seven checkpoints identical again. |
| Verified turn solution | New native layout, conflict recovery and strain fit | 567.9 s. Correct 1,804 × 101,329 dimensions. Three strict layout hashes differ. |
| Original native layout | Regenerated recovery, strain, Reader plan and surface exports | All 50 recovery maps and all 50 strain maps agree. All 300 arrays in the native ZIP and 100 corrected TIFF arrays match the public release exactly. Re-export including stored CT took 132.3 s. |
| Public CT and a 128 × 64 native patch | Resampled the five-depth overview from 71 chunks | All 8,192 pixels and peak values exactly match with the release geometry. On the Mac layout 640 intensities differ, with mean absolute error 0.148 on the 0–255 scale across all pixels. |
| Original geometry and raw CT | Regenerated a Reader V5 control window from 35 chunks | All 3,096,576 voxels and normalized inputs match. CPU linear probability MAE 0.00005755, maximum 0.00037554. |

Across 23 accepted slabs the dynamic solver recorded 3,865 s of summed worker time. The historical jobs recorded 28,591 s on different hardware. These are aggregate worker times. The wall time includes staggered worker starts, and the historical comparison cannot isolate the effect of the solver change.

The full Reader plan contains 91,592 windows in 51 bands. The prior GPU run covered 4,988,803,345 supported pixels. This check did not rerun full Reader inference. It also did not rerun full WSM or download a new full CT overview. No claim is made for end-to-end CUDA throughput.

### Where the fresh layout differs

The saved Linux fit used 32,743,123 springs and the Mac fit used 32,743,120. Different compilers or floating-point behavior could contribute. The exact cause is unresolved. The verifier reports mismatches for the raw geometry, recovered overlaps and strain field.

Regular support intersection over union is 99.9772%. Among 70,329,313 shared native cells, 64,166,238 have identical coordinates and 70,303,940 agree within one scan voxel. **1,454 differ by over six voxels**, with a maximum of 83.36. The comparison uses the same pixel positions without realignment. Use the original release geometry when exact registration matters. Do not silently substitute the Mac fit or tune geometry against ink.

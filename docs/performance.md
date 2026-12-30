# Four-grid performance and geometry

New runs use the same four shifted WSM v3 grids on both scans. The CPU solver first groups strongly connected patches, then lets every patch move on the original graph until a full cut finds no improvement. The sparse direct layout uses a traced fit for PHerc1667 and a relaxed fit for PHerc0846B. The final pass penalizes both compression and stretch and guards against local reversals. CT and Reader sample that same final surface.

## CPU wall time

| Stage on Apple M5, 32 GB | PHerc1667 | PHerc0846B |
|---|---:|---:|
| Independent slab solves, Max | 8.12 s | 199.85 s |
| Independent slab solves, this pipeline | 2.86 s | 169.51 s |
| Speedup for slab solves | 2.84× | 1.18× |
| Saved graph through initial layout, including slab solves | 50.22 s | 552.36 s |
| Final surface fit, including loading and packing | 13.97 s | 89.59 s |

The first two rows are medians on the same input graphs, with eight workers over 15 slabs on 1667 and five workers over 23 slabs on 846B. We ran four pairs and two pairs respectively. The optimized solver reproduced all turn and component arrays from our unrestricted baseline. Max uses a different solver and can produce different assignments.

The last two rows are separate single observations with five OpenMP threads for layout. The 846B graph time includes 7.80 s to open the saved packets. A subsequent 1667 replay took **64.69 s** from graph to final surface. A replay of the final fit alone on 846B took **69.65 s**. The saved coordinates, normals, source indices and packed maps matched the benchmark on both scans.

These timings exclude CT download, WSM inference, graph construction, CT export and ink inference. Max was faster in the [earlier paired WSM test](max.md#wsm-throughput-and-numerical-fidelity) on 128 PHerc1667 windows. We have no paired end-to-end speed measurement.

## Whole-scroll geometry

The references are Forrest’s published [1667](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/) and [846B](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0846B/segments/max-unroll-20261229/) maps. We score our final packed maps at quarter-voxel resolution. Pairs are **across the sheet / along the scroll axis**.

| Metric | 1667 ours | 1667 Max | 846B ours | 846B Max |
|---|---:|---:|---:|---:|
| Regular area, cm² ↑ | 1,115.56 | 1,102.40 | 5,912.63 | 6,368.54 |
| Continuous 48-edge runs ↑ | 83.94% / 79.29% | 83.11% / 75.92% | 48.02% / 48.15% | 42.75% / 40.14% |
| Median scale error ↓ | 0.738% / 0.733% | 1.829% / 3.512% | 0.690% / 0.572% | 0.777% / 0.797% |
| 95th percentile scale error ↓ | 3.54% / 4.13% | 6.97% / 12.99% | 7.10% / 4.32% | 4.72% / 4.74% |
| Edges longer than twice nominal ↓ | 0.014% | 0.417% | 0.069% | 0.281% |
| Nonlocal neighbor within five voxels | 0.045% | 0.095% | 0.187% | 0.010% |

On both scrolls we saw better continuity and lower median distortion. On 846B Max covered more area, had fewer very close nonlocal neighbors and had lower across-sheet error at the 95th percentile. Both scans informed development. These checks measure surface geometry. They cannot establish true sheet identity or ink accuracy.

* **Area** sums measured quads with consistent orientation and all four sides strictly between 4 and 16 voxels. Duplicated material can inflate area.
* **Continuity** is the fraction of measured starting points with a complete 48-edge run in the stated direction. Each edge must be strictly between 4 and 16 voxels.
* **Scale error** uses complete 12-edge arcs of length L and measures `max(L/96, 96/L) − 1`. Broken arcs are excluded. The two maps can cover different material.
* **Proximity** counts vertices with a neighbor within five CT voxels at least 48 grid steps away in the flat map. Tight real layers can trigger this diagnostic.

## Check a surface

After `unroll` or `run`, run the audit from the final surface directory. Use the same scan name as the original command. The audit checks parent hashes, packed normals, source indices, Reader coordinates and the window schedule. It also recomputes area, continuity, scale, angle and proximity statistics. It needs enough RAM for the whole map and reads no model weights.

```sh
cd runs/1667/surface
VESUVIUS_SCROLL=PHerc1667 OMP_NUM_THREADS=5 python -m vesuvius_unroll.benchmark.baked .. ../audit.json
```

For earlier measurements see the [original replay](results.md) and [Max comparison](max.md). The [replay guide](replay.md) separates historical output checks from verification of a new run.

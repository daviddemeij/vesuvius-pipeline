# PHerc1667 comparison with max

> These measurements describe the original pipeline. See [current defaults and whole-scroll results](performance.md) for the faster solver and final surface fit.

[Forrest's public code](https://github.com/SuperOptimizer/max/tree/c501e824482c30330e56ce6e73a1e04379f9f332) separates WSM, voting, sign recovery, counting turns, laying the surface and reading ink. We measured the stages below independently. The [December 27 public surface](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/) names revision `a22c889`, which was unavailable in the public GitHub history when we checked.

**Takeaway.** Max processed the same CT tiles 25% faster at its usual batch size. Our rolling CPU code built a smaller graph more quickly. We measured the stages separately. We have no single end-to-end Max time.

## Whole-scroll times for our pipeline

| Complete PHerc1667 stage | Measured time | Source |
|---|---:|---|
| WSM, 45,123 active tiles | 90m 50s | Historical RTX 4090 worker |
| Graph construction | 14m 07s | Historical rolling graph receipt |
| Solve and ordered layout | 4m 01s | Standalone M5 replay of that graph |
| Flattened CT render and export | 4m 21s | Colab replay |
| Reader V5, 16,889 windows | 79m 07s | Colab T4 replay |

These components add to **1h 53m for flat CT** and **3h 12m including Reader**. They ran separately. This sum excludes setup and handoffs, and a streaming run can overlap graph work with inference. The 10.71-second slab benchmark is a component of solving. Do not add it again. The historical 4090 worker also produced auxiliary fields. The standalone benchmark below only writes the fields needed for unrolling.

## WSM throughput and numerical fidelity

One RTX 4090, same 128 dense windows from PHerc1667, same WSM v3 EMA. The long-lived Max process and our CUDA graph both ran one warm-up grid, followed by four timed grids of 32 tiles. The timed section reads a shared local box, runs inference and writes packed fields. It excludes CT downloads, loading weights, compilation, warm-up, quality checks and voting. A single dense region leaves uncertainty about throughput on sparse or deformed parts of the scroll.

| Path | Wall time | Tiles/s | Speed vs ours | Phase error > ½ turn | Band MAE |
|---|---:|---:|---:|---:|---:|
| Our calibrated SM89, BF16, batch 4 | 14.92 s | 8.58 | 1.00× | **0.0329%** | 0.02601 |
| Max BF16, batch 1 | 12.22 s | 10.47 | 1.22× | 0.0450% | 0.02605 |
| Max dec8, batch 1 | 11.90 s | 10.75 | 1.25× | 0.0598% | **0.02521** |
| Max dec8, batch 4 | **11.73 s** | **10.91** | **1.27×** | 0.0876% | **0.02521** |

The numerical reference is a separate PyTorch forward pass on every tile, with FP32 weights, one tile at a time, autocast off and TF32 disabled. All variants had identical foreground masks. We evaluated 18,204,039 cells above 0.35 on the reference band. Each tile has arbitrary sign and additive phase, so we removed the median offset for each sign and selected the sign with fewer half-turn outliers. Band MAE averages absolute differences on foreground, scaled to 0–1. These measure **agreement with a model**, which cannot establish the true sheet identity or text. Outliers were concentrated on a few tiles. Tile-level values, all grid times and direct comparisons against our implementation are in [the GPU receipt](evidence/1667-gpu.json).

Max's [production driver](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/bench/p3/whole9.py) uses a persistent WSM server and the default batch of one. Its [precision file](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/data/wsm-dec8.set) selects 8-bit decoder sites. Batch four saved only 0.17 seconds over batch one here. BF16 kept most of the speed advantage with fewer large deviations.

### Where might the GPU speedup come from?

With the same WSM v3 checkpoint and crop, our path used 116.6 ms per tile, Max BF16 used 95.5 ms and Max dec8 used 93.0 ms. Most of the difference already appears in BF16. The timers include field packing, host transfers and disk writes. The BF16 runs also use different batch sizes and implementations, so we cannot assign 21.1 ms to a specific kernel.

- Our [SM89 attention path](../vesuvius_unroll/wsm/kernels/wsm2.py) pads 48-channel heads to 64 and uses PyTorch FlashAttention. Max's [attention implementation](https://github.com/SuperOptimizer/nwc/blob/366fa71b2ed7b16364fec5b0987e9df5262d8145/src/attn_cu.c#L150) handles multiples of 16, including 48. Only a kernel trace could quantify any saving. Simply removing our padding does not bring in that implementation.
- Our [host copy](../vesuvius_unroll/wsm/kernels/fused.py#L114) synchronizes the CUDA stream before returning a batch. [Max](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/src/wsm.c#L483) launches the next batch before collecting the previous one. Both overlap CPU work with GPU work.
- The [Max model](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/src/wsmnet.h) executes through nwc, which also has its own [convolutions](https://github.com/SuperOptimizer/nwc/blob/366fa71b2ed7b16364fec5b0987e9df5262d8145/src/conv_cu.c). A matched microbenchmark should separate device compute, copies and packing before changing the current inference path.

## How much work would a whole 1667 pass do?

We counted nonzero voxels on the complete verified level-2 scan. The set of 45,123 nonempty windows in our plan matched the historical active IDs exactly. Applying Max's 0.1% foreground threshold to our own windows alone would remove 1,211. The Max schedule also changes the lattice origin, terminal faces and mask, so differences in counts cannot establish how much real papyrus either plan misses.

| Schedule and runtime | Active windows | Estimated warm 4090 time |
|---|---:|---:|
| Current schedule, current engine | 45,123 | 87.7 min |
| Current schedule, Max BF16 batch 1 | 45,123 | 71.8 min |
| Current schedule, Max dec8 batch 1 | 45,123 | 69.9 min |
| Max schedule, Max dec8 batch 1 | 42,728 | 66.2 min |

These are **projections** from the one dense box. They exclude setup, remote I/O, skipped windows, device idle time, retries, duplicate work between machines, voting, layout and ink. The cleanest test of a faster runtime would keep our current schedule.

We replayed Max's [14 slab boxes](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/bench/contest/1667-slabs.txt), [coarse mask preparation](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/bench/contest/prepopen.py) and [C predicates](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/src/wsm.c) using the organizers' level-5 and level-2 CT. Of 62,560 candidates, 42,731 passed the coarse mask and another three failed the raw foreground test. These are counts from our implementation of the published rules. No production Max tile manifest was available to check them. [Per-slab counts and source digests](evidence/1667-workload.json).

To reproduce, use a fresh working directory with the package installed. Set `MAX` to the checkout, `PLAN` to our generated 1667 plan folder and `CT` to the complete local level-2 chunk store.

```sh
export VESUVIUS_SCROLL=PHerc1667
python -m vesuvius_unroll.benchmark.max_count --contest "$MAX/tools/bench/contest"
VESUVIUS_CT="$CT" python -m vesuvius_unroll.benchmark.max_count --plan "$PLAN"
```

We did not run the entire Max workflow. Its [Linux cluster driver](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/bench/contest/run.sh) expects additional local inputs including `cut1e-9.npz` and `tozarr.py`. The available T4 is also below the GPU runtime's minimum [compute capability 8.0](https://github.com/SuperOptimizer/nwc/blob/366fa71b2ed7b16364fec5b0987e9df5262d8145/src/cc.c#L43). The 4090 allocation covered the paired region. Max's own sign recovery, global layout, grading and ink stages remain untimed.

## CPU voting and graph construction

On the Apple M5 we took the 128 paired windows from a separate T4 inference, quantized phase to steps of 1/2048 and verified both formats decoded to the same fields. The Max and rolling builders each received the same box, tile positions, masks, bands and centerline. The stopwatch includes field reads and graph writes. Max runs as a child process with eight threads. Our in-process harness uses five decoding workers and up to eight OpenMP threads. It omits checkpoint writing and stream coordination. We excluded one warm-up and took the median of three alternating trials.

| Builder | Median | Patches | Stored bytes |
|---|---:|---:|---:|
| Max `uw vote --keep 2` | 1.509 s | 18,441 | 63,871,230 |
| Our rolling graph | 0.216 s | 17,848 | 4,852,528 |

Max preserves dense labels, phase and tile votes. The rolling builder emits a different, more compact representation. Their patch boundaries, signs and links can differ. The 6.97× ratio describes this crop only. Both jobs ended before solving. [Timing logs and field digests](evidence/1667-votes.json).

## What changes if we use Forrest's slab solver?

On our cached PHerc1667 graph we gave both programs the same 15 overlapping slabs, seeds, weighted links and integer offsets. They cover 2,550,986 patches and 10,494,416 links before overlap. The [original C solver](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/uw/uwsheets.c#L1065) uses the [published sector settings](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/bench/contest/ready.py#L14). Its angular slots come from our patch centroids. Native max uses the first cell. Our graph uses 15 slabs and Forrest's own [1667 plan](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/bench/contest/1667-slabs.txt) uses 14.

| Solver | Concurrent slabs × requested threads | Median wall time for all slabs | Weighted absolute error |
|---|---:|---:|---:|
| max sectors | 4 × 2 | 9.18 s | 0.003607 |
| Dynamic cuts | 8 × 1 | 10.71 s | 0.003566 |
| max sectors | 2 × 4 | 11.20 s | 0.003607 |
| max sectors | 1 × 8 | 13.30 s | 0.003607 |

Three runs per configuration on one Apple M5, alternating order, largest inputs first. Timings include graph reads and solution writes. They exclude shared initialization, packaging, scoring and later refinement. The thread budget is nominal. Max also starts a pair of threads for coarse graphs. All differences were rescored independently as the sum of weight times absolute turn discrepancy divided by the sum of weights. The dynamic solver had lower error on each of the 15 slabs. Of 12,908,057 links counting overlaps, 47,348 got different relative turn assignments.

Running slabs one at a time took 39.63 s with dynamic cuts, 41.28 s with max requesting one thread and 12.83 s with max requesting eight. Those times show why worker settings matter. Even the best scheduled gain of 1.52 s could be hidden by GPU work.

### Hold the rest of the reconstruction fixed

All 15 original dynamic outputs matched the control's turn and component arrays. We substituted the 15 max solutions after checking each input digest, then ran our normal global refinement, ordered layout and strain fit again. Max produced the same objective with each thread setting. We used its eight-thread outputs for the downstream check.

| After our common downstream stages | Dynamic cuts | max sectors |
|---|---:|---:|
| Final weighted error | 0.00366665 | 0.00366829 |
| Regular area | 1,115.901 cm² | 1,115.889 cm² |
| Horizontal runs | 83.318% | 83.334% |
| Vertical runs | 78.412% | 78.415% |
| Long edges | 0.01707% | 0.01689% |
| Distant sheet positions within 6 voxels | 0.18526% | 0.18455% |

The median nearest-surface displacement was 0.25 scan voxels in both directions. The 95th percentile was 0.56 voxels. These are geometric comparisons against the other fit. They do not measure text accuracy. The separate [published-surface comparison](results.md) covers Forrest's own complete result.

## Repeat the CPU benchmark

Use the Mac build below with a separate checkout at the pinned revision. The tiny wrapper exposes the original C entry point without the unrelated network and GPU code. Use a fresh output directory and set `TURNS` to the turns directory of the PHerc1667 replay in [the replay guide](replay.md).

```sh
printf '%s\n' 'int cmd_solve(int,char**); int main(int n, char **args){return cmd_solve(n,args);}' > solve.c
clang -O3 -mcpu=native -std=gnu23 -pthread -Wl,-dead_strip -o max-solve "$MAX/tools/uw/uwsheets.c" solve.c
export VESUVIUS_SCROLL=PHerc1667 WINDING_SLAB_SOLVER=dynamic
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m vesuvius_unroll.benchmark.max_solve ./max-solve "$TURNS" runs/paired.json --threads 1 8
python -m vesuvius_unroll.benchmark.max_parallel ./max-solve "$TURNS" runs/scheduled --repeats 3
```

The second command produces provisional solutions under `runs/scheduled/{dynamic,max8}/early/`. To repeat the solver substitution, use a separate graph replay workspace for each variant and copy only the corresponding `early/` there before `unroll`. Verify that all 15 graph hashes pass and the solver log records 15 reuses. [Timing runs, input hashes and scores](evidence/1667-max.json).

## Forrest's geometric checks

We ran the [upstream C checker](https://github.com/SuperOptimizer/max/blob/c501e824482c30330e56ce6e73a1e04379f9f332/tools/uw/geocheck/geocheck.c) on both surfaces. To keep support comparable we omitted bridges and ambiguous positions, set measured support to grade 2, used the same centerline and used the upstream preliminary 8 and 12 voxel thickness bounds. These are geometry-only checks. The full upstream fault score uses CT-derived thickness, scan evidence and different masks. Multiple flags can apply to one point.

| Flagged measured points | Forrest's published strip | Our replay | Our replay with max slab solves |
|---|---:|---:|---:|
| A neighbor over 16 voxels away | 1.369% | 0.098% | 0.097% |
| Triangle intersection | 0.157% | 0.062% | 0.062% |
| Fold or same-turn duplication | 1.244% | 1.308% | 1.308% |
| Another turn closer than the assumed minimum thickness | 5.095% | 7.287% | 7.292% |

The choice of solver had little effect on proximity. Our layout deserves a closer look where neighboring turns are crowded. The checker uses triangle geometry and turn identity, so its proximity test differs from counting pairs of distant grid nodes within six voxels. Its long-edge metric counts affected points, while the separate replay score counts edges.

```sh
clang -std=gnu23 -mcpu=native -O3 -pthread -o geocheck "$MAX/tools/uw/geocheck/geocheck.c"
python -m vesuvius_unroll.benchmark.max_geo ./geocheck "$REFERENCE" --out runs/max-geo.json
python -m vesuvius_unroll.benchmark.max_geo ./geocheck "$REFERENCE" --layout "$LAYOUT" --out runs/our-geo.json
```

[Raw geometry checks](evidence/1667-geocheck.json) include the upstream program output and SHA-256 digests.

## Repeat the matched WSM and voting tests

Use separate Linux checkouts of [microc](https://github.com/SuperOptimizer/microc/tree/6290473bb5447c2b7c2142ddd06e271f494426ac), [nwc](https://github.com/SuperOptimizer/nwc/tree/366fa71b2ed7b16364fec5b0987e9df5262d8145) and [max](https://github.com/SuperOptimizer/max/tree/c501e824482c30330e56ce6e73a1e04379f9f332). Set `ROOT` to an absolute directory containing those three checkouts. Build with the target CPU's instruction set. A build from another machine failed with an illegal instruction on our Xeon E5-2697A v4. We rebuilt nwc and Max on the target without changing their source.

```sh
export MCCDIR="$ROOT/mcc" NWC="$ROOT/nwc" MCUDA_DRIVER=libcuda
(cd "$ROOT/microc" && sh libc/ext/fetch.sh zlib-1.4 zstd-1.5.7 c-blosc-1.21.6 libjpeg-turbo-2.1.5.1 xxHash-0.8.3 bearssl-0.6 curl-8.11.0 && make -j2 desk-install DEST="$MCCDIR")
(cd "$NWC" && make MB= -j8 MCC="$MCCDIR/mcc" build/libnwc.a)
(cd "$ROOT/max" && sh build.sh wsm)
vesuvius-unroll models
export WEIGHTS="$PWD/models/wsm_v3.pt" VESUVIUS_SCROLL=PHerc1667
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python "$ROOT/max/tools/wsmextract.py" "$WEIGHTS" "$ROOT/w.pt.zst"
mkdir "$ROOT/roi" && cd "$ROOT/roi"
paired_wsm() { python -m vesuvius_unroll.benchmark.max_wsm "$@" --root "$ROOT" --weights "$WEIGHTS"; }
paired_wsm prep ready
paired_wsm ours standalone
paired_wsm max runb1 --batch 1
paired_wsm max runb4 --batch 4
paired_wsm max bfloat1 --batch 1 --precision bf16
for name in runb1 runb4 bfloat1; do
  paired_wsm compare standalone --prior "$name"
done
python -m vesuvius_unroll.benchmark.max_fp32 --weights "$WEIGHTS" --out fp32.json
```

The measured FP32 comparison ran in two passes, every fourth tile and then the complement. The replay above uses a single pass. For the voting experiment, use the four `standalone-1/tiles` through `standalone-4/tiles` directories from the T4 run as `$FIELDS/grid1` through `$FIELDS/grid4`. Build from the pipeline checkout with `MAX` pointing to the pinned source. A different GPU produces a different input fixture.

```sh
printf '%s\n' 'int cmd_vote(int,char**); int main(int n, char **args){return cmd_vote(n,args);}' > vote.c
clang -O3 -mcpu=native -std=gnu23 -pthread -Wl,-dead_strip -I/opt/homebrew/include -L/opt/homebrew/lib -o max-vote "$MAX/tools/uw/uwvote.c" "$MAX/tools/uw/uwsheets.c" vote.c -lzstd
clang -std=gnu23 -O3 -mcpu=native -I"$MAX/src" -I/opt/homebrew/include -L/opt/homebrew/lib -shared -fPIC -o pack.so vesuvius_unroll/benchmark/wt_pack.c -lzstd
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python -m vesuvius_unroll.benchmark.max_vote "$FIELDS" "$PWD/max-vote" "$PWD/pack.so" "$MAX/tools/bench/contest/1667-umb.txt" runs/vote1
```

# CUDA Cholesky coaddition

## Enable it

Install the optional CUDA dependencies on a host with a compatible NVIDIA driver:

```sh
python -m pip install '.[gpu]'
```

Select the backend in the ordinary PyImcom JSON configuration:

```json
"LAKERNEL": "GPUCholesky"
```

If `LAKERNEL` is omitted, PyImcom uses `Cholesky`. The bundled
[`default_config.json`](../configs/default_config.json) explicitly selects
`Iterative`. CPU jobs do not import CuPy or initialize CUDA. An explicit GPU
request fails clearly if CUDA cannot initialize or the computation cannot
finish. PyImcom does not substitute a CPU solve.
Use `CUDA_VISIBLE_DEVICES` to select the device, and keep `KAPPAC`, image layers,
masks, target PSFs, and other scientific settings as usual.

## What is solved

For each output position, let \(b\) be the overlaps of its target PSF with the
selected input-pixel PSFs. Let \(A\) be the input–input overlap matrix, including
the configured flat penalty, and let \(C\) be the target PSF squared norm. For
every configured node, the backend solves

\[
  (A+\lambda_j I)w_j=b, \qquad \lambda_j=C\,\mathrm{KAPPAC}_j.
\]

For more than one node, the existing PyImcom reduced-basis selector combines
the candidates at each output position. It is the same selector used by stock
Cholesky, not a separate noise/leakage optimization rule. Native pixel
selection, the overlap cutoff, target PSFs, stamp order, taper, and FITS
product structure are retained. No translation-only dither assumption is made.

## Where the speed comes from

- **Input and PSF preparation.** Input preparation uses the stock masks and
  exposure readers with bounded workers. WCS state is private to each worker.
  A generated cosmic-ray mask draws only its detector's portion of the
  original random stream.
  The common overlap path projects each input PSF to the output grid as it
  is needed. It reuses the output sky grid within a projection and applies an
  equivalent composed transform for supported TAN, STG, and TAN-SIP WCS
  combinations. Other WCS types use their ordinary coordinate transforms.
- **Overlap reuse within a run.** FFTs generate the required correlation lags.
  A rolling cache retains the correlation planes and native-pixel overlap tiles
  still referenced by neighboring stamps. CUDA gathers the exact selected
  rows and evaluates the same D5512 interpolation stencil. A nonzero
  `FLATPEN` adds the stock exposure-pair penalty on the device after assembly.
  Zero `FLATPEN` needs no additional GPU pass. The cache is not carried
  across blocks or jobs.
- **Wide solves.** FP32 Cholesky factors supply preconditioners. Mixed-precision
  iterative refinement applies corrections to the original system. The
  explicit-weight path checks the FP64 residual, with a preconditioned Krylov
  retry and direct FP64 CUDA Cholesky available when needed. If an overlap has
  a sufficiently negative eigenvalue to break factorization, the GPU estimates
  and checks the lowest eigenvalue and applies the stock diagonal repair.
  Single-node Gaussian targets can use a full output-mode transform to
  propose two short corrections. They pass the FP64 residual check on every
  original target column before using those weights. If more corrections
  are needed, they reuse the original factor. On the tuned CUDA path, large,
  weakly regularized stamps go directly to a blocked FP64 Cholesky solve to
  avoid the cost of repeated refinement. If the blocked factor has small
  pivots, CUDA retries with native FP64 Cholesky. Closely spaced regularization
  nodes use the tighter residual check for explicit weights. No target modes
  are removed.
- **Adjoint image application.** On stable multi-node stamps, the backend
  estimates the small mixing tables from stationary energies and the
  resolvent identity. It packs the initial weights and residuals of all nodes
  into two shared work buffers. Because the shifted matrices are symmetric,
  applying the weights to an input layer \(d\) can use
  \(w_j^\mathsf{T}d=b^\mathsf{T}(A+\lambda_j I)^{-1}d\). The high-accuracy
  work can then refine a small number of image-layer and exposure-indicator
  columns rather than every output weight column. Every node with a nonzero
  mixing coefficient uses a narrow solve that must meet the FP64 residual
  tolerance. If factorization, contraction, a layer solve, or the mixing-table
  checks fail, the stamp is solved with explicit GPU weights.
- **Device transfers.** Memory-aware CUDA streams overlap assembly and solves.
  The GPU applies the weights and transfers the reduced stamp products, not
  all intermediate weights. The existing PyImcom code blends the finished
  products in host RAM and writes the output.

## Where to read the code

The private implementation lives in [`src/pyimcom/_gpu`](../src/pyimcom/_gpu).

- `driver.py` connects PyImcom's input and output stamps to the GPU pipeline.
  It also dispatches the explicit-weight solve for configurations that use
  stock overlap assembly.
- `pipeline.py` owns the solve streams, ordered result delivery, and pinned
  host transfers. `overlap_atlas.py` owns the assembly stream and the lifetime
  of its overlap caches. The streams exchange events when the matrices are ready.
- `projection.py` reprojects the PSFs. `overlap_host.py` and `overlap_cuda.py`
  build the FFT correlation tables and gather the selected native overlaps.
- `refinement.py` and `modes.py` implement the numerical solves.
  `regularization.py` applies the stock node selection and matrix repair.
  `adjoint.py` handles the fast multi-node application to image layers.

## Compatibility and validation

Multiple target PSFs, split PSFs, non-D5512 interpolators, Fourier PSF
reweighting, and on-disk overlap storage retain the stock overlap assembly and
use the CUDA solver for explicit weights, as do requests to visualize a stamp.
To retain a stamp's full weights without plotting, prepare the input stamps,
call `block.coadd_output_stamps(sim_mode=True)`, and then call
`block.outstamps[j][i](save_t=True)`. Ordinary fused GPU coadds do not run this
explicit setup. These features are not subject to the speedups below.
The fastest fixed-point routines were verified
with cuBLAS 13.10.1 (`nvidia-cublas==13.10.1.6`). Other compatible cuBLAS
versions can use the GPU, but may use a slower CUDA numerical path.

The fast path is validated against the **final science and white-noise images**.
It is not a claim that every weight, diagnostic, or discrete penalty decision
matches stock PyImcom. Diagnostic maps are produced and compared separately.
The OpenUniverse run passed the separate diagnostic limits. Some H158
diagnostics did not.

The matched patch runs used automatic FFT sizing, an RTX 5070 Ti, four allowed CPU cores, one CPU
BLAS thread, and `KAPPAC = [1e-5, 1e-4, 1e-3]`. Timing ran from decoded FITS
inputs in host RAM to coadds and diagnostic maps in host RAM, including
PSF reprojection. FITS I/O, validation, and blind synthetic warm-up were
excluded. The benchmarks used the same inputs, masks, and halo in both
backends. The H158 run used regenerated PSFs and omitted unavailable mask
inputs on both sides. The published coadd was not the timing or accuracy
reference.

| Matched patch | Stock Cholesky | CUDA Cholesky | Speedup |
|---|---:|---:|---:|
| OpenUniverse, 128 × 128, 6 detectors | 341.18 s | 11.64 s | 29.3× |
| H158 block (21, 21), 512 × 512, 7 detectors | 11,795.53 s | 104.20–108.57 s | 108.6–113.2× |

The H158 range is from two CUDA runs with the same configuration. Both
resolved image layers passed relative L2 ≤ \(10^{-6}\) on the full
patch and separately in every represented detector-edge band. These are
patch benchmarks, not timings of PyImcom's full FITS-to-FITS command.

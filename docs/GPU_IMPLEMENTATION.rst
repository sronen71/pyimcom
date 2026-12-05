CUDA Cholesky coaddition
========================

Enable it
---------

Install the optional CUDA dependencies on a host with a compatible NVIDIA driver:

.. code-block:: bash

   python -m pip install '.[gpu]'

Select the backend in the ordinary PyImcom JSON configuration:

.. code-block:: json

   "LAKERNEL": "GPUCholesky"

If ``LAKERNEL`` is omitted, PyImcom uses ``Cholesky``. The bundled
``configs/default_config.json`` explicitly selects
``Iterative``. CPU jobs do not import CuPy or initialize CUDA. An explicit GPU
request fails clearly if CUDA cannot initialize or the computation cannot
finish. It does not substitute a CPU solve.
Use ``CUDA_VISIBLE_DEVICES`` to select the device, and keep ``KAPPAC``, image layers,
masks, target PSFs, and other scientific settings as usual.

What is solved
--------------

For each output position, let :math:`b` be the overlaps of its target PSF with the
selected input-pixel PSFs. Let :math:`A` be the input–input overlap matrix, including
the configured flat penalty, and let :math:`C` be the target PSF squared norm. For
every configured node, the backend solves

.. math::

   (A+\lambda_j I)w_j=b, \qquad \lambda_j=C\,\mathrm{KAPPAC}_j.

For more than one node, the solver combines the candidates at each output
position using PyImcom's noise and leakage rules. A weak or closely spaced grid
combines the weights in an orthonormal basis on CUDA to avoid amplifying
roundoff. Native pixel selection, the overlap cutoff, target PSFs, stamp order,
taper, and FITS product structure are retained.

Where the speed comes from
--------------------------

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
  ``FLATPEN`` adds the stock exposure-pair penalty on the device after assembly.
  Zero ``FLATPEN`` needs no additional GPU pass. The cache is not carried
  across blocks or jobs. If the optional native-pair cache does not fit,
  selected overlaps are still assembled on CUDA.
- **Device transfers.** Memory-aware CUDA streams overlap assembly and solves.
  The GPU applies the weights and transfers the reduced stamp products, not
  all intermediate weights. The existing PyImcom code blends the finished
  products in host RAM and writes the output.

Solve selection
---------------

Every path computes explicit weights. For CUDA, the backend chooses one primary
solve for a shifted system. A rejected fast solve goes directly to native
FP64 CUDA Cholesky on the same matrix, without trying other fast methods.

.. list-table::
   :header-rows: 1

   * - Shifted system
     - Primary solve
     - What it checks
   * - Multiple nodes, or a single node ineligible for the mode solve
     - Mixed-precision refinement with an FP32 factor
     - FP64 residual on every target column. Weak or close nodes use the tighter tolerance. Krylov corrections can continue from the current weights with the same factor.
   * - Large, weakly regularized single node on the tuned path
     - Blocked FP64 Cholesky
     - Factorization status and small pivots
   * - Other single nodes eligible for the mode solve
     - Gaussian mode corrections
     - FP64 residual on the full original target grid. No target modes are removed.
   * - No fixed-point FP64 math available
     - Native FP64 Cholesky
     - Factorization status

If a shifted matrix is indefinite, PyImcom's stock diagonal repair still
applies. It uses the lowest eigenvalue of the original overlap, with a checked
estimate or a dense computation.
The orthonormal reduced system uses the same repair for its candidate weights
and trial shifts so they all describe one symmetric operator.
For separated nodes, the reduced system uses the certified solve residuals
when it forms the leakage matrix. This keeps the decision near a regularization
boundary from treating approximate node weights as exact.

Where to read the code
----------------------

The private implementation lives in ``src/pyimcom/_gpu``.

- ``driver.py`` connects PyImcom's input and output stamps to the GPU pipeline.
  It also dispatches the explicit-weight solve for configurations that use
  stock overlap assembly.
- ``pipeline.py`` owns the solve streams, ordered result delivery, and pinned
  host transfers. ``overlap_atlas.py`` owns the assembly stream and the lifetime
  of its overlap caches. The streams exchange events when the matrices are ready.
- ``projection.py`` reprojects the PSFs. ``overlap_host.py`` and ``overlap_cuda.py``
  build the FFT correlation tables and gather the selected native overlaps.
- ``refinement.py``, ``modes.py``, and ``direct.py`` implement the numerical solves.
  ``regularization.py`` applies node selection and matrix repair.

Compatibility and validation
----------------------------

Multiple target PSFs, split PSFs, non-D5512 interpolators, Fourier PSF
reweighting, and on-disk overlap storage retain the stock overlap assembly and
use the CUDA solver for explicit weights, as do requests to visualize a stamp.
When any ``KAPPAC`` is below ``1e-5``, the fused path evaluates the overlap stencil
and applies the weights in FP64. A weak grid, or one with a node less than twice
its predecessor, uses the orthonormal reduced solve. Both changes stay on GPU.
On nearly aligned test stamps these results are checked against an independent
extended-precision solve of the same overlap problem, since stock rounding can
itself exceed the image tolerance.
To retain a stamp's full weights without plotting, prepare the input stamps,
call ``block.coadd_output_stamps(sim_mode=True)``, and then call
``block.outstamps[j][i](save_t=True)``. Ordinary fused GPU coadds do not run this
explicit setup. These features are not subject to the speedups below.
The fastest fixed-point routines were verified
with cuBLAS 13.10.1 (``nvidia-cublas==13.10.1.6``). Other compatible cuBLAS
versions can use the GPU, but may use a slower CUDA numerical path.

The fast path is validated against the **final science and white-noise images**.
It is not a claim that every weight, diagnostic, or discrete penalty decision
matches stock PyImcom. Diagnostic maps are produced and compared separately.
The OpenUniverse run passed the separate diagnostic limits. Some H158
diagnostics did not.

The matched patch runs used automatic FFT sizing, an RTX 5070 Ti, four allowed CPU cores, one CPU
BLAS thread, and ``KAPPAC = [1e-5, 1e-4, 1e-3]``. Timing ran from decoded FITS
inputs in host RAM to coadds and diagnostic maps in host RAM, including
PSF reprojection. FITS I/O, validation, and blind synthetic warm-up were
excluded. The benchmarks used the same inputs, masks, and halo in both
backends. The H158 run used regenerated PSFs and omitted unavailable mask
inputs on both sides. The published coadd was not the timing or accuracy
reference.

.. list-table::
   :header-rows: 1

   * - Matched patch
     - Stock Cholesky
     - CUDA Cholesky
     - Speedup
   * - OpenUniverse, 128 × 128, 6 detectors
     - 341.18 s
     - 12.02 s
     - 28.4×
   * - H158 block (21, 21), 512 × 512, 7 detectors
     - 11,795.53 s
     - 109.39–110.52 s
     - 106.7–107.8×

The pre-change H158 CUDA run took 109.54 s with the same setup. Both image
layers passed relative L2 ≤ :math:`10^{-6}` on the full patch and separately in
every represented detector-edge band. These are patch benchmarks, not timings
of PyImcom's full FITS-to-FITS command.

The subsequent hardening checks timed the old and fixed builds under the same
conditions. The H158 CUDA times were 112.56 s and 112.92 s, respectively, with
the fixed build 104.5× faster than the matched CPU reference. Both image layers and all
detector-edge bands remained below :math:`6.87 \times 10^{-7}` relative L2.
The stock comparison still found differences in 20 regularization pixels and
13 effective-coverage pixels on the 512 by 512 patch, down from 49 and 475.

Reproduce the matched H158 run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The data loader, stock runner, and comparison command live in
``spatial-transient-detection``. From this checkout, with those inputs available
and PyImcom installed, run:

.. code-block:: bash

   study=/path/to/spatial-transient-detection
   export PYTHONPATH="$study${PYTHONPATH:+:$PYTHONPATH}"
   config="$study/benchmarks/configs/roman_imcom_h158_block21_multikappa.json"
   output=/path/to/h158-results
   python -m benchmarks.roman_imcom cpu --config "$config" --output "$output"
   python scripts/benchmark_gpu.py gpu --fast-coadd --gpu-warmup --config "$config" --output "$output"
   python -m benchmarks.roman_imcom_compare --config "$config" --output "$output"

The runner warms the GPU with unrelated synthetic inputs before timing.
The shipped backend chooses the FFT size automatically. Use ``--no-native-cache``
to disable reuse of native-pixel overlap tiles during both warm-up and timing.
The optional ``gpu_solve_streams`` config limit also applies to both runs.

Cropped benchmark stamps report exposure weights only over the retained columns.
The GPU stamp records mark this scope explicitly. The ordinary FITS coadd
still computes the full stamp weights.

Test on a CUDA host
-------------------

.. code-block:: bash

   PYIMCOM_REQUIRE_CUDA=1 python -m pytest tests/pyimcom/test_gpu_cholesky.py tests/pyimcom/test_gpu_infrastructure.py

The detector-free tests also run in ordinary CPU CI. The CUDA tests require a
working GPU and exercise the fused and explicit-weight paths. The tuned
blocked FP64 tests additionally require the cuBLAS build noted above.

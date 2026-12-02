"""Build and hold PSF overlaps for the GPU coaddition pipeline.

This module owns the overlap assembly stream. It keeps only the correlation
planes and native-pair tiles needed by future stamps. Solve streams wait on
the recorded events before using the Gram matrix and target overlaps.
"""

import os
from collections import Counter, deque
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import irfft2, rfft2

from .adjoint import AdjointUnavailable, solve_adjoint_products
from .encoded_overlap import OverlapEncoder
from .mode_cuda import PackedResidual
from .overlap_cuda import (
    NativePairCache,
    PackedOverlapTables,
    correlation_fft_size,
    native_table_descriptors,
    overlap_kernels,
)
from .overlap_host import HostCorrelationPrep, correlation_indices, native_correlation_windows
from .refinement import RefinementInfo
from .regularization import solve_regularization_nodes, solve_single_node


def _overlap_cache_plan(stamp_anchors, group_sizes, nfft, table_width):
    """Count references and size the tables whose lifetimes overlap."""
    group_refs, pair_refs = Counter(), Counter()
    group_windows, pair_windows = {}, {}
    for i, anchors in enumerate(stamp_anchors):
        for a in anchors:
            group_refs[a] += 1
            group_windows[a] = group_windows.get(a, (i, i))[0], i
        for pair in combinations_with_replacement(anchors, 2):
            pair_refs[pair] += 1
            pair_windows[pair] = pair_windows.get(pair, (i, i))[0], i
    changes = np.zeros(len(stamp_anchors) + 1, dtype=np.int64)
    plane = 8 * table_width**2
    spectrum = 16 * nfft * (nfft // 2 + 1)
    for a, (first, last) in group_windows.items():
        size = (spectrum + plane) * group_sizes[a]  # FFTs and input-to-target planes
        changes[first] += size
        changes[last + 1] -= size
    for (a, b), (first, last) in pair_windows.items():
        na, nb = group_sizes[a], group_sizes[b]
        size = plane * (na * (na + 1) // 2 if a == b else na * nb)
        changes[first] += size
        changes[last + 1] -= size
    return group_refs, pair_refs, int(changes.cumsum().max())


class OverlapAtlas:
    """A rolling cache of projected groups, correlation planes and native Gram tiles."""

    def __init__(
        self,
        cp,
        ps,
        groups,
        tiles,
        geometry,
        projection,
        target,
        c,
        kappac,
        width,
        cache,
        *,
        leakage_limit,
        noise_limit,
        fft_grid=None,
        encode=False,
        host_workers=0,
    ):
        self.cp = cp
        local = {}
        for key, spec in groups.items():
            ids = list(spec.sources)
            mapping = np.full(max(ids) + 1, -1, dtype=np.int32)
            mapping[ids] = np.arange(len(ids), dtype=np.int32)
            local[key] = mapping
        self.tiles = {k: (xy, anchor, local[anchor][labels]) for k, (xy, anchor, labels) in tiles.items()}
        assert all(np.all(labels >= 0) for _, _, labels in self.tiles.values())
        self.projection, self.width = projection, width
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.groups, self.pairs, self.cross = {}, {}, {}
        self.pending_spectra = {}
        self.gpu_spectrum_groups = 0
        self.host_spectrum_uploads = 0
        self.active_key, self.active = None, None
        self.uploads = deque()
        self.projected_groups = self.correlation_planes = self.interpolated_entries = 0
        self.encoded_stamps = 0
        self.replays = []
        self.profile = bool(os.environ.get("IMCOM_PROFILE"))
        self.events = []
        self.adjoint_rejections = Counter()
        self.adjoint_refinements = Counter()
        self.assemble_host_seconds = self.gram_host_seconds = 0.0
        self.nc, self.scale = np.int32(ps.PSFOvl.nc), np.float64(ps.PSFGrp.dscale)
        self.c, self.kappac = c, kappac
        self.penalty = c * float(kappac[0])
        self.leakage_limit, self.noise_limit = leakage_limit, noise_limit
        if len(kappac) > 1:
            from ..lakernel import build_reduced_T_wrap

            self.select_weights = build_reduced_T_wrap
        routine_path = Path(ps.__file__).with_name("routine.py")
        self.gram_kernel, self.cached_gram, self.cross_kernel, pair_kernel = overlap_kernels(
            cp, routine_path, width, self.scale, windowed=True
        )
        self.encoder = (
            OverlapEncoder(cp, routine_path, windowed=True, mirror_factor=False) if encode else None
        )
        self.native = NativePairCache(cp, pair_kernel, self.tiles, (rows for rows, _ in geometry), cache)
        psf_width = ps.PSFGrp.nsamp
        nfft = correlation_fft_size(psf_width, int(self.nc)) if fft_grid is None else fft_grid
        if nfft % 2 or nfft < psf_width + int(self.nc):
            raise ValueError("correlation grid does not cover the required lags")
        self.pack = PackedOverlapTables(cp, nfft, int(self.nc))
        stamp_anchors = [self.anchors(selected) for selected, _ in geometry]
        self.group_sizes = {k: len(v.sources) for k, v in groups.items()}
        self.group_refs, self.pair_refs, rolling_bytes = _overlap_cache_plan(
            stamp_anchors, self.group_sizes, nfft, self.pack.width
        )
        self.windows = native_correlation_windows(self.tiles, self.pair_refs, int(self.nc), self.scale)
        self.full_window = (0, self.pack.width, 0, self.pack.width)
        self.cache_bytes = (
            rolling_bytes + 8 * self.native.arena_size + sum(20 * len(xy) for xy, _, _ in self.tiles.values())
        )
        # PyImcom retains only the target spectrum. Recover its original
        # sampled support before padding to the smaller correlation grid.
        target_psf = irfft2(target, s=(ps.PSFGrp.nfft,) * 2)[:psf_width, :psf_width]
        spectrum = rfft2(target_psf, s=(nfft, nfft))
        with self.stream:
            self.target = cp.asarray(spectrum)
        self.host = None
        if host_workers:
            from cupyx import empty_pinned

            self.host = HostCorrelationPrep(
                projection,
                stamp_anchors,
                self.group_sizes,
                spectrum,
                nfft,
                int(self.nc),
                empty_pinned,
                host_workers,
                self.windows,
            )

    def anchors(self, selections):
        return tuple(sorted({self.tiles[k][1] for k, _ in selections}))

    def _upload(self, host):
        device = self.cp.asarray(host)
        # Keep the pinned input alive through the asynchronous copy.
        self.uploads.append((self.stream.record(), host))
        while self.uploads and self.uploads[0][0].done:
            self.uploads.popleft()
        return device

    def spectrum(self, key):
        if key not in self.groups:
            raw, spectrum = self.pending_spectra.pop(key)
            if spectrum is None:
                nfft = self.pack.nfft
                self.groups[key] = self.cp.fft.rfft2(self._upload(raw), s=(nfft, nfft))
            else:
                self.groups[key] = self._upload(spectrum)
                self.host_spectrum_uploads += 1
            self.gpu_spectrum_groups += 1
        return self.groups[key]

    def _new_tables(self, planes, windows, key):
        if self.host:
            values = self.host.take(key)
            if values is not None:
                self.correlation_planes += len(values)
                return self._upload(values)
        a = self.spectrum(key[0])
        b = self.target if key[1] is None else self.spectrum(key[1])
        pairs = correlation_indices(self.group_sizes, key)
        window = self.windows.get(key, self.full_window)
        y0, y1, x0, x1 = window
        a_stride = a.strides[0]
        tables = self.cp.empty((len(pairs), y1 - y0, x1 - x0), dtype=self.cp.uint64)
        windows.extend([window] * len(pairs))
        for k, (i, j) in enumerate(pairs):
            planes.append(
                (
                    a.data.ptr + i * a_stride,
                    b.data.ptr + j * a_stride,
                    tables.data.ptr + k * tables.strides[0],
                )
            )
        return tables

    def _activate(self, anchors):
        if self.active_key == anchors:
            return self.active
        cp = self.cp
        # Consume projections in first-use order. A group whose tables all
        # arrive from the CPU never needs a spectrum in device memory.
        for a in anchors:
            if a not in self.groups and a not in self.pending_spectra:
                self.pending_spectra[a] = self.host.group(a) if self.host else (self.projection.get(a), None)
                self.projected_groups += 1
        if self.host:
            self.host.advance()
        ends = np.r_[0, np.cumsum([self.group_sizes[a] for a in anchors])]
        npsf = int(ends[-1])
        lookup = np.empty((npsf, npsf, 2), dtype=np.uint64)
        offsets = {}
        cross = np.empty(npsf, dtype=np.uint64)
        planes, windows = [], []
        for i, a in enumerate(anchors):
            offsets[a] = ends[i]
            if a not in self.cross:
                self.cross[a] = self._new_tables(planes, windows, (a, None))
            v = self.cross[a]
            cross[ends[i] : ends[i + 1]] = v.data.ptr + np.arange(len(v), dtype=np.uint64) * v.strides[0]
            for j, b in enumerate(anchors[i:], i):
                pair = a, b
                if pair not in self.pairs:
                    v = self._new_tables(planes, windows, pair)
                    y0, _, x0, _ = self.windows[pair]
                    self.pairs[pair] = v, native_table_descriptors(v, y0, x0)
                _, descriptors = self.pairs[pair]
                if i == j:
                    u, w = np.triu_indices(self.group_sizes[a])
                    lookup[ends[i] + u, ends[i] + w] = descriptors
                else:
                    lookup[ends[i] : ends[i + 1], ends[j] : ends[j + 1]] = descriptors.reshape(
                        self.group_sizes[a], self.group_sizes[b], 2
                    )
        self.pack(planes, windows)
        self.correlation_planes += len(planes)
        self.active_key = anchors
        self.active = cp.asarray(lookup[np.triu_indices(npsf)]), cp.asarray(cross), offsets, npsf
        return self.active

    def prepare(self, geometry, columns=None):
        """Queue the symmetric Gram and target overlaps, returning their readiness events."""
        start = perf_counter()
        cp = self.cp
        selections, target = geometry
        with self.stream:
            start_cuda = self.stream.record() if self.profile else None
            anchors = self.anchors(selections)
            planes, cross, offsets, npsf = self._activate(anchors)
            end_tables = self.stream.record() if self.profile else None
            center = (target[0] + target[-1]) / 2
            xy, labels = [], []
            for key, rows in selections:
                points, anchor, exposures = self.tiles[key]
                group = exposures + np.int32(offsets[anchor])
                xy.append(points if rows is None else points[rows])
                labels.append(group if rows is None else group[rows])
            xy = cp.asarray(np.concatenate(xy) - center)
            target_xy = cp.asarray((target if columns is None else target[columns.ravel()]) - center)
            g = cp.asarray(np.concatenate(labels))
            s, n, nc = np.int32(self.pack.width), len(xy), self.nc
            inv_ds = np.float64(1 / self.scale)
            start_gram = perf_counter()
            gathered = self.native.gather(selections, offsets, planes, npsf, s, nc, inv_ds)
            tiles = (n + 31) // 32
            if self.encoder is not None and PackedResidual.supports(n):
                # A replay after eviction needs the original planes, but not
                # the native tile arena, which can already be reused.
                retained = tuple(self.pairs[p] for p in combinations_with_replacement(anchors, 2))

                def replay(_retained=retained):
                    self.replays.append(None)
                    dense = cp.empty((n, n), dtype=cp.float64)
                    self.gram_kernel(
                        (tiles, tiles),
                        (32, 8),
                        (planes, xy, g, dense, s, np.int32(n), np.int32(npsf), nc, inv_ds),
                    )
                    return dense

                gram = self.encoder(planes, xy, g, s, npsf, nc, inv_ds, self.penalty, gathered, replay)
                self.encoded_stamps += 1
            else:
                gram = cp.empty((n, n), dtype=cp.float64)
                kernel = self.cached_gram if gathered else self.gram_kernel
                kernel(
                    (tiles, tiles),
                    (32, 8),
                    (planes, xy, g, gram, s, np.int32(n), np.int32(npsf), nc, inv_ds) + gathered,
                )
            self.native.release(selections)
            self.gram_host_seconds += perf_counter() - start_gram
            self.interpolated_entries += n * (n + 1) // 2
            end_gram = self.stream.record()
            rhs = self.cross_kernel(
                cross,
                xy / self.scale,
                target_xy / self.scale,
                g,
                s,
                np.int32(n),
                nc,
                size=n * len(target_xy),
                shape=None if columns is None else columns.shape,
            ).reshape(len(target_xy), n)
            for a in anchors:
                self.group_refs[a] -= 1
                if not self.group_refs[a]:
                    self.groups.pop(a, None)
                    self.pending_spectra.pop(a, None)
                    del self.cross[a]
            for pair in combinations_with_replacement(anchors, 2):
                self.pair_refs[pair] -= 1
                if not self.pair_refs[pair]:
                    del self.pairs[pair]
            ready = self.stream.record()
        if self.profile:
            self.events.append(("tables", start_cuda, end_tables))
            self.events.append(("native_gram", end_tables, end_gram))
            self.events.append(("rhs", end_gram, ready))
        self.assemble_host_seconds += perf_counter() - start
        return gram, rhs, ready, end_gram

    def weights(self, stamp, prepared, *, solver, adjoint_inputs=None):
        """Consume the overlaps on a solve stream, returning products or explicit weights."""
        cp = self.cp
        gram, rhs, ready, gram_ready = prepared
        cp.cuda.get_current_stream().wait_event(gram_ready)
        e = cp.cuda.get_current_stream().record() if self.profile else None
        if len(self.kappac) > 1:
            cp.cuda.get_current_stream().wait_event(ready)
            if not len(rhs):
                values = (cp.zeros_like(rhs, dtype=cp.float32),) + tuple(
                    cp.empty(0, dtype=cp.float32) for _ in range(3)
                )
                return values, ()
            values = None
            if adjoint_inputs is not None and not getattr(solver, "adjoint_disabled", False):
                try:
                    data, n_exposures = adjoint_inputs(stamp)
                    values = solve_adjoint_products(
                        solver,
                        gram,
                        rhs.T,
                        data,
                        n_exposures,
                        c=self.c,
                        kappac=self.kappac,
                        leakage_limit=self.leakage_limit,
                        noise_limit=self.noise_limit,
                        select=self.select_weights,
                    )
                    self.adjoint_refinements.update(values.refined_nodes)
                    info = tuple(RefinementInfo(1, None, False, used_adjoint=True) for _ in self.kappac)
                except (
                    AdjointUnavailable,
                    cp.linalg.LinAlgError,
                    cp.cuda.memory.OutOfMemoryError,
                    solver.blas.CUBLASError,
                ) as exc:
                    # Repeated speculation is not useful after the numerical
                    # fast-path checks have failed. Keep the original solve.
                    solver.adjoint_disabled = True
                    reason = str(exc) if isinstance(exc, AdjointUnavailable) else type(exc).__name__
                    self.adjoint_rejections[reason] += 1
            if values is None:
                values, info = solve_regularization_nodes(
                    solver,
                    gram,
                    rhs.T,
                    c=self.c,
                    kappac=self.kappac,
                    leakage_limit=self.leakage_limit,
                    noise_limit=self.noise_limit,
                    select=self.select_weights,
                )
            if self.profile:
                self.events.append(("solve", e, cp.cuda.get_current_stream().record()))
            return values, info
        w, info = solve_single_node(
            solver,
            gram,
            rhs.T,
            self.penalty,
            overwrite_overlap=True,
            enforce_tolerance=self.certify,
            fp32_output=True,
            targets_ready=ready,
        )
        if self.profile:
            self.events.append(("solve", e, cp.cuda.get_current_stream().record()))
        if info.used_mode_basis:
            noise, dot = solver.weight_diagnostics
        else:
            noise, dot = cp.sum(w * w, axis=0), cp.sum(w * rhs.T, axis=0)
        return (
            w.T.astype(cp.float32, order="C", copy=False),
            (1 - (dot + self.penalty * noise) / self.c).astype(cp.float32),
            noise.astype(cp.float32),
            cp.full(len(rhs), self.penalty, dtype=cp.float32),
        ), (info,)

    def synchronize(self):
        self.stream.synchronize()
        self.uploads.clear()

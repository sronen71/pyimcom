"""Assemble PSF overlaps on one stream and keep them until their last stamp."""

import os
from collections import Counter, deque
from functools import cache, partial
from itertools import chain, combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import irfft2, rfft2

from .overlap_cuda import (
    NativePairCache,
    PackedOverlapTables,
    correlation_fft_size,
    native_table_descriptors,
    overlap_kernels,
)
from .overlap_host import HostCorrelationPrep, correlation_layout, native_correlation_windows
from .regularization import (
    single_node_products,
    solve_regularization_nodes,
    solve_single_node,
    weak_regularization,
)


@cache
def _add_flat_penalty(cp):
    return cp.ElementwiseKernel(
        "raw int32 labels, raw int32 exposure, raw float64 offsets, int32 n, int32 npsf, float64 flat",
        "float64 gram",
        """
        const int a=labels[i/n], b=labels[i%n];
        gram -= offsets[(long)a*npsf+b];
        if (exposure[a]==exposure[b]) gram += flat;
        """,
        "imcom_add_flat_penalty",
    )


def _overlap_cache_plan(stamp_anchors, group_sizes, nfft, table_width):
    """Count references and size the tables whose lifetimes overlap."""
    refs, windows = Counter(), {}
    for i, anchors in enumerate(stamp_anchors):
        # A None second anchor denotes the target cross correlations and the input FFT.
        pairs = chain(((a, None) for a in anchors), combinations_with_replacement(anchors, 2))
        for pair in pairs:
            refs[pair] += 1
            windows[pair] = windows.get(pair, (i, i))[0], i
    changes = np.zeros(len(stamp_anchors) + 1, dtype=np.int64)
    plane = 8 * table_width**2
    spectrum = 16 * nfft * (nfft // 2 + 1)
    for (a, b), (first, last) in windows.items():
        na = group_sizes[a]
        if b is None:
            size = (spectrum + plane) * na
        else:
            size = plane * (na * (na + 1) // 2 if a == b else na * group_sizes[b])
        changes[first] += size
        changes[last + 1] -= size
    return refs, int(changes.cumsum().max())


class OverlapAtlas:
    """A rolling cache of projected groups, correlation planes and native Gram tiles."""

    def __init__(self, cp, ps, inputs, projection, target, width, cache, node_options, host_workers):
        self.cp = cp
        groups, tiles, geometry = inputs
        c, kappac = node_options["c"], node_options["kappac"]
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
        self.active_key, self.active = None, None
        self.uploads = deque()
        self.stats = dict(
            projected_groups=0,
            gpu_spectrum_groups=0,
            cached_correlation_planes=0,
            full_selected_entries=0,
            assemble_host_seconds=0.0,
            gram_host_seconds=0.0,
        )
        self.host_spectrum_uploads = 0
        self.profile = bool(os.environ.get("IMCOM_PROFILE"))
        self.events = []
        self.nc, self.scale = np.int32(ps.PSFOvl.nc), np.float64(ps.PSFGrp.dscale)
        self.c = c
        self.penalty = c * float(kappac[0])
        self.fp64 = weak_regularization(kappac)
        self.flat_penalty = np.float64(ps.PSFOvl.flat_penalty)
        if self.flat_penalty:
            self.group_exposures = {key: tuple(spec.sources) for key, spec in groups.items()}
        self.solve_many = None
        if len(kappac) > 1:
            from ..lakernel import build_reduced_T_wrap

            self.solve_many = partial(solve_regularization_nodes, select=build_reduced_T_wrap, **node_options)
        routine_path = Path(ps.__file__).with_name("routine.py")
        self.gram_kernel, self.cached_gram, self.cross_kernel, pair_kernel = overlap_kernels(
            cp, routine_path, width, self.scale, fp64=self.fp64
        )
        self.native = NativePairCache(cp, pair_kernel, self.tiles, (rows for rows, _ in geometry), cache)
        psf_width = ps.PSFGrp.nsamp
        nfft = correlation_fft_size(psf_width, int(self.nc))
        self.pack = PackedOverlapTables(cp, nfft, int(self.nc))
        stamp_anchors = [self.anchors(selected) for selected, _ in geometry]
        self.group_sizes = {k: len(v.sources) for k, v in groups.items()}
        self.refs, rolling_bytes = _overlap_cache_plan(stamp_anchors, self.group_sizes, nfft, self.pack.width)
        pairs = (key for key in self.refs if key[1] is not None)
        self.windows = native_correlation_windows(self.tiles, pairs, int(self.nc), self.scale)
        self.cache_bytes = (
            rolling_bytes + 8 * self.native.arena_size + sum(20 * len(xy) for xy, _, _ in self.tiles.values())
        )
        # Recover the target support before padding to the smaller FFT grid.
        target_psf = irfft2(target, s=(ps.PSFGrp.nfft,) * 2)[:psf_width, :psf_width]
        spectrum = rfft2(target_psf, s=(nfft, nfft))
        with self.stream:
            self.target = cp.asarray(spectrum)
        self.host = None
        if host_workers:
            fft = spectrum, nfft, int(self.nc)
            self.host = HostCorrelationPrep(
                projection, stamp_anchors, self.group_sizes, fft, host_workers, self.windows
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
            self.stats["gpu_spectrum_groups"] += 1
        return self.groups[key]

    def _new_tables(self, planes, key):
        if self.host:
            values = self.host.take(key)
            if values is not None:
                self.stats["cached_correlation_planes"] += len(values)
                return self._upload(values)
        a = self.spectrum(key[0])
        b = self.target if key[1] is None else self.spectrum(key[1])
        pairs, window, shape = correlation_layout(self.group_sizes, self.windows, key, self.pack.width)
        a_stride = a.strides[0]
        tables = self.cp.empty(shape, dtype=self.cp.uint64)
        a0, b0, dest = a.data.ptr, b.data.ptr, tables.data.ptr
        plane_stride = tables.strides[0]
        for k, (i, j) in enumerate(pairs):
            planes.append((a0 + i * a_stride, b0 + j * a_stride, dest + k * plane_stride, *window))
        return tables

    def _activate(self, anchors):
        if self.active_key == anchors:
            return self.active
        cp = self.cp
        # Only groups with missing host tables need spectra in device memory.
        for a in anchors:
            if a not in self.groups and a not in self.pending_spectra:
                self.pending_spectra[a] = self.host.group(a) if self.host else (self.projection.get(a), None)
                self.stats["projected_groups"] += 1
        if self.host:
            self.host.advance()
        ends = np.r_[0, np.cumsum([self.group_sizes[a] for a in anchors])]
        npsf = int(ends[-1])
        lookup = np.empty((npsf, npsf, 2), dtype=np.uint64)
        offsets = {}
        cross = np.empty(npsf, dtype=np.uint64)
        planes = []
        for i, a in enumerate(anchors):
            offsets[a] = ends[i]
            if a not in self.cross:
                self.cross[a] = self._new_tables(planes, (a, None))
            v = self.cross[a]
            cross[ends[i] : ends[i + 1]] = v.data.ptr + np.arange(len(v), dtype=np.uint64) * v.strides[0]
            for j, b in enumerate(anchors[i:], i):
                pair = a, b
                if pair not in self.pairs:
                    v = self._new_tables(planes, pair)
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
        self.pack(planes)
        self.stats["cached_correlation_planes"] += len(planes)
        if self.flat_penalty:
            # Stock PSFOvl uses full projected group sizes, even for selected rows.
            sizes = np.diff(ends)
            counts = np.repeat(sizes, sizes)
            exposure = np.fromiter(
                (e for anchor in anchors for e in self.group_exposures[anchor]), np.int32, count=npsf
            )
            self.flat_terms = (
                cp.asarray(exposure),
                cp.asarray(self.flat_penalty / np.sqrt(np.multiply.outer(counts, counts))),
            )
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
            nn, ng = np.int32(n), np.int32(npsf)
            inv_ds = np.float64(1 / self.scale)
            start_gram = perf_counter()
            gathered = self.native.gather(selections, offsets, planes, npsf, s, nc, inv_ds)
            tiles = (n + 31) // 32
            gram = cp.empty((n, n), dtype=cp.float64)
            kernel = self.cached_gram if gathered else self.gram_kernel
            args = planes, xy, g, gram, s, nn, ng, nc, inv_ds
            kernel((tiles, tiles), (32, 8), args + gathered)
            if self.flat_penalty:
                _add_flat_penalty(cp)(g, *self.flat_terms, nn, ng, self.flat_penalty, gram)
            self.stats["gram_host_seconds"] += perf_counter() - start_gram
            self.stats["full_selected_entries"] += n * (n + 1) // 2
            end_gram = self.stream.record()
            coords = xy / self.scale, target_xy / self.scale
            m, shape = len(target_xy), None if columns is None else columns.shape
            rhs = self.cross_kernel(cross, *coords, g, s, nn, nc, size=n * m, shape=shape).reshape(m, n)
            for a in anchors:
                self.refs[a, None] -= 1
                if not self.refs[a, None]:
                    self.groups.pop(a, None)
                    self.pending_spectra.pop(a, None)
                    del self.cross[a]
            for pair in combinations_with_replacement(anchors, 2):
                self.refs[pair] -= 1
                if not self.refs[pair]:
                    del self.pairs[pair]
            ready = self.stream.record()
        if self.profile:
            self.events.append(("tables", start_cuda, end_tables))
            self.events.append(("native_gram", end_tables, end_gram))
            self.events.append(("rhs", end_gram, ready))
        self.stats["assemble_host_seconds"] += perf_counter() - start
        return gram, rhs, ready, end_gram

    def weights(self, prepared, *, solver):
        """Consume overlaps on a solve stream and return explicit weights."""
        cp = self.cp
        gram, rhs, ready, gram_ready = prepared
        if not len(rhs):
            empty = cp.empty(0, dtype=cp.float32)
            return cp.empty_like(rhs, dtype=cp.float32), empty, empty, empty
        stream = cp.cuda.get_current_stream()
        stream.wait_event(gram_ready)
        e = stream.record() if self.profile else None
        if self.solve_many is not None:
            stream.wait_event(ready)
            result, _ = self.solve_many(solver, gram, rhs.T)
        else:
            result = solve_single_node(
                solver, gram, rhs.T, self.penalty, overwrite_overlap=True, targets_ready=ready
            )
        if self.profile:
            self.events.append(("solve", e, stream.record()))
        if self.solve_many:
            return result
        return single_node_products(solver, result, rhs.T, self.penalty, self.c, fp64_weights=self.fp64)

    def synchronize(self):
        self.stream.synchronize()
        self.uploads.clear()

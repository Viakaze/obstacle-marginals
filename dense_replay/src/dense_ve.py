"""Exact joint and once-projected readers on handoff windows with many candidates.

Each all-candidate window stores, for every candidate object i, mode m and declared beam j,
the predicted first-return bin d[i, m, j] (values >= b[j] do not intercept the beam), the
corridor flags h[i, m, q] and the historical readings obs.  Mode 0 is absent; the independent
prior is (2, 8, 2, 2, 3, 3)/20.

Instead of enumerating worlds (capped enumeration stops at 1,296 local assignments per
component), this module runs variable elimination over object modes and first-return
depth accumulators D_k = min(D_{k-1}, d[o_k, X_{o_k}, j]).  It produces, for every
independent component c, the unnormalized tables

    T_c[0, s]   = P(S_c = s)             (prior x historical likelihood, signatures s)
    T_c[r, s]   = P(S_c = s, sweep q_r clear)

over the depth signatures S_c of the declared future slots that meet the component, for
both readers.  The once-projected reader replaces prior x history by the product of the
historical object marginals.  Every risk after any prefix of received returns is then a
ratio of contractions of these tables with the range-likelihood columns of the readings.

Arithmetic is float64 by default.  With exact=True every table holds Python integers:
priors are integers, indicator tables are 0/1 and each reading row of the kernel is scaled
by a common power of two so threshold ties are decided exactly.
"""

from __future__ import annotations

import heapq
import json
from fractions import Fraction
from math import gcd, prod
from pathlib import Path

import numpy as np

PRIOR = (2, 8, 2, 2, 3, 3)
N_BINS = 121
DIRECT_LIMIT = 4096  # build a beam factor as one table when its size stays below this


# ----------------------------------------------------------------------------- range laws
def law_nominal(historical: bool = True) -> np.ndarray:
    """Nominal 121-bin range law (0.75 m Laplace scale, 25% uniform).  Matches the
    reference enumeration convention where historical and future normalizations use two
    algebraically equal float64 expressions that can differ in the last bit."""
    g = np.arange(N_BINS)
    raw = np.exp(-abs(g[:, None] - g[None, :]) / 1.5)
    if historical:
        return 0.75 * raw / raw.sum(axis=0, keepdims=True) + 0.25 / 121
    return 0.75 * (raw / raw.sum(axis=0)) + 0.25 / 121


def law_fitted(historical: bool = True) -> np.ndarray:
    """KITTI-fitted law (0.50 m Laplace scale, 20% uniform), expression of the primary cohort
    (`kitti_sensor.kernel(1.0, 0.20)`, used for historical and future returns alike)."""
    bins = np.arange(N_BINS)
    raw = np.exp(-np.abs(bins[:, None] - bins[None, :]) / 1.0)
    raw /= raw.sum(axis=0, keepdims=True)
    return (1 - 0.20) * raw + 0.20 / N_BINS


LAWS = {"nominal": law_nominal, "fitted": law_fitted}


def exact_rows(law: np.ndarray) -> np.ndarray:
    """Integer kernel: each reading row z is scaled by one power of two, so ratios inside a row
    equal the ratios of the binary64 entries exactly."""
    rows = []
    for row in law:
        ratios = [float(x).as_integer_ratio() for x in row]
        top = max(b for _, b in ratios)
        rows.append([a * (top // b) for a, b in ratios])
    return np.array(rows, dtype=object)


# ----------------------------------------------------------------------------- windows
def groups(mask: np.ndarray) -> list[list[int]]:
    """Connected components of objects that share at least one declared beam."""
    remaining = [{i} for i in range(len(mask))]
    for hit in mask.T:
        scope = set(map(int, np.flatnonzero(hit)))
        if not scope:
            continue
        linked = [x for x in remaining if x & scope]
        remaining = [x for x in remaining if not x & scope] + [set.union(*linked)]
    return sorted((sorted(v) for v in remaining), key=lambda item: item[0])


class Window:
    def __init__(self, npz: Path, arrivals: Path):
        with np.load(npz) as data:
            self.d_raw, self.h_raw, self.b_raw, self.obs_raw = (
                data[k] for k in ("d", "h", "b", "obs")
            )
        self.d = self.d_raw.astype(int)
        self.h = self.h_raw.astype(bool)
        self.bg = self.b_raw.astype(int)
        self.obs = self.obs_raw.astype(int)
        a = json.loads(Path(arrivals).read_text())
        self.arr = [(int(j), int(z)) for j, z in zip(a["indices"], a["bins"])]
        self.n = len(self.d)
        self.pre = len(self.obs)
        self.nb = len(self.bg)
        self.nq = self.h.shape[2] if self.h.ndim == 3 else 9
        self.mask = (
            (self.d < self.bg[None, None, :]).any(axis=1)
            if self.n
            else np.zeros((0, self.nb), bool)
        )
        self.components = groups(self.mask)
        # equivalent modes: identical depths on all beams and identical corridor flags
        self.classes = []
        for i in range(self.n):
            seen = {}
            for m in range(6):
                key = (self.d_raw[i, m].tobytes(), self.h_raw[i, m].tobytes())
                if key not in seen:
                    seen[key] = [m, 0]
                seen[key][1] += PRIOR[m]
            self.classes.append([tuple(v) for v in seen.values()])

    def structural(self) -> list[bool]:
        """Structural exposure criterion (Proposition 7)."""
        if self.n == 0:
            return [True] * self.nq
        mask, pre = self.mask, self.pre
        joint_groups = self.components
        past = groups(mask[:, :pre])
        exposed = mask[:, pre:].any(axis=1)
        obstacle = self.h.any(axis=1)
        out = []
        for block in obstacle.T:
            relevant = set(i for g in joint_groups if any(block[g]) for i in g)
            exposed_set = set(np.flatnonzero(block | exposed)) & relevant
            out.append(all(len(set(g) & exposed_set) <= 1 for g in past))
        return out


# ----------------------------------------------------------------------------- elimination
def _product(factors, dims):
    order, seen = [], set()
    for vs, _ in factors:
        for v in vs:
            if v not in seen:
                seen.add(v)
                order.append(v)
    pos = {v: k for k, v in enumerate(order)}
    out = None
    for vs, t in factors:
        t = np.asarray(t, dtype=t.dtype if isinstance(t, np.ndarray) else object)
        perm = sorted(range(len(vs)), key=lambda k: pos[vs[k]])
        if perm != list(range(len(vs))):
            t = np.transpose(t, perm)
        shape = [1] * len(order)
        for k in perm:
            shape[pos[vs[k]]] = dims[vs[k]]
        t = t.reshape(shape)
        out = t if out is None else out * t
    if out is None:
        out = np.ones((), dtype=float)
    return order, out


def elimination_order(scopes, dims, keep):
    nbr: dict[int, set[int]] = {}
    for s in scopes:
        for v in s:
            nbr.setdefault(v, set()).update(s)
    for v in nbr:
        nbr[v].discard(v)

    def weight(v):
        return dims[v] * prod(dims[u] for u in nbr[v])

    heap = [(weight(v), v) for v in nbr if v not in keep]
    heapq.heapify(heap)
    order, done = [], set()
    while heap:
        w, v = heapq.heappop(heap)
        if v in done:
            continue
        current = weight(v)
        if current != w:
            heapq.heappush(heap, (current, v))
            continue
        order.append(v)
        done.add(v)
        ns = nbr.pop(v)
        for a in ns:
            nbr[a].discard(v)
            nbr[a].update(ns - {a})
        for a in ns:
            if a not in keep and a not in done:
                heapq.heappush(heap, (weight(a), a))
    return order


class TooLarge(RuntimeError):
    """An intermediate table would exceed the requested number of entries."""


def eliminate(factors, dims, keep, exact=False, limit=None):
    """Sum out every variable outside `keep`; return (vars, table).  Float tables are rescaled
    by one positive constant per intermediate factor, which leaves all ratios unchanged.
    With `limit`, raise TooLarge before forming any product with more entries."""
    order = elimination_order([vs for vs, _ in factors], dims, set(keep))
    store = {k: f for k, f in enumerate(factors)}
    bucket: dict[int, set[int]] = {}
    for k, (vs, _) in store.items():
        for v in vs:
            bucket.setdefault(v, set()).add(k)
    nxt = len(store)
    largest = 0
    for v in order:
        ids = bucket.pop(v, set())
        if not ids:
            continue
        if limit is not None:
            scope = set()
            for k in ids:
                scope.update(store[k][0])
            if prod(dims[u] for u in scope) > limit:
                raise TooLarge(prod(dims[u] for u in scope))
        inv = [store.pop(k) for k in ids]
        for vs, _ in inv:
            for u in vs:
                if u != v:
                    bucket[u].difference_update(ids)
        allv, t = _product(inv, dims)
        largest = max(largest, t.size)
        ax = allv.index(v)
        t = np.asarray(t.sum(axis=ax), dtype=object if exact else float)
        allv = allv[:ax] + allv[ax + 1 :]
        if not exact:
            top = t.max() if t.size else 0.0
            if top > 0:
                t = np.asarray(t / top, dtype=float)
        else:
            g = 0
            for x in t.flat:
                g = gcd(g, x)
                if g == 1:
                    break
            if g > 1:
                t = np.asarray(t // g, dtype=object)
        store[nxt] = (tuple(allv), t)
        for u in allv:
            bucket.setdefault(u, set()).add(nxt)
        nxt += 1
    if limit is not None:
        scope = set()
        for vs, _ in store.values():
            scope.update(vs)
        if prod(dims[u] for u in scope) > limit:
            raise TooLarge(prod(dims[u] for u in scope))
    allv, t = _product(list(store.values()), dims)
    largest = max(largest, t.size)
    return allv, t, largest


# ----------------------------------------------------------------------------- component model
class Component:
    """Factors of one independent component for one range law (historical and future rows)."""

    def __init__(self, w: Window, objs: list[int], laws: tuple, exact: bool):
        self.w, self.objs, self.exact = w, objs, exact
        self.hist_law, self.law = laws
        self.dims: dict[int, int] = {}
        self.vid = 0
        self.ovar = {}
        for i in objs:
            self.ovar[i] = self._new(len(w.classes[i]))
        self.sweeps = [
            q
            for q in range(w.nq)
            if any(w.h[i, rep, q] for i in objs for rep, _ in w.classes[i])
        ]
        self.hist = []  # historical likelihood factors
        self.future_beams = []  # (slot index, objects on the beam)
        for j in range(w.nb):
            on = [i for i in objs if w.mask[i, j]]
            if not on:
                continue
            if j < w.pre:
                self.hist.extend(self._beam(j, on, rows=[self.hist_law[int(w.obs[j])]]))
            else:
                self.future_beams.append((j - w.pre, on))

    def _new(self, size):
        v = self.vid
        self.vid += 1
        self.dims[v] = size
        return v

    def _table(self, values):
        return (
            np.array(values, dtype=object)
            if self.exact
            else np.array(values, dtype=float)
        )

    def _depths(self, i, j):
        return [
            min(int(self.w.bg[j]), int(self.w.d[i, rep, j]))
            for rep, _ in self.w.classes[i]
        ]

    def _beam(self, j, on, rows=None, bvar=None):
        """First-return factors of beam j.  With `rows` (one likelihood row per batch index, None
        meaning a row of ones) the reading is absorbed; with rows=None the final depth is returned
        as an open variable (signature mode)."""
        bg = int(self.w.bg[j])
        deps = [self._depths(i, j) for i in on]
        sizes = [len(x) for x in deps]
        vars_ = [self.ovar[i] for i in on]
        reach = sorted({bg} | {v for x in deps for v in x})

        def lik(row, depth):
            return 1 if row is None else row[depth]

        width = len(rows) if rows is not None else len(reach)
        if prod(sizes) * width <= DIRECT_LIMIT:
            grid = np.full(sizes, bg, dtype=int)
            for k, x in enumerate(deps):
                shape = [1] * len(sizes)
                shape[k] = sizes[k]
                grid = np.minimum(grid, np.array(x).reshape(shape))
            if rows is not None:
                tab = self._table([[lik(row, v) for v in grid.flat] for row in rows])
                if bvar is None:
                    return [(tuple(vars_), tab[0].reshape(sizes))]
                return [((bvar,) + tuple(vars_), tab.reshape([len(rows)] + sizes))]
            s = self._new(len(reach))
            index = {v: k for k, v in enumerate(reach)}
            ind = np.zeros(sizes + [len(reach)], dtype=int)
            flat = grid.reshape(-1)
            ind.reshape(-1, len(reach))[
                np.arange(flat.size), [index[v] for v in flat]
            ] = 1
            tab = self._table(ind.tolist()) if self.exact else ind.astype(float)
            return s, reach, [(tuple(vars_) + (s,), tab)]
        # chain of depth accumulators D_k = min(D_{k-1}, depth of object k)
        factors = []
        prev_var, prev_vals = None, [bg]
        for k, (var, x) in enumerate(zip(vars_, deps)):
            last = k == len(vars_) - 1
            if last and rows is not None:
                tab = self._table(
                    [
                        [[lik(row, min(a, b)) for b in x] for a in prev_vals]
                        for row in rows
                    ]
                )
                if bvar is None:
                    tab = tab[0]
                    factors.append(
                        ((var,), tab[0]) if prev_var is None else ((prev_var, var), tab)
                    )
                else:
                    factors.append(
                        ((bvar, var), tab[:, 0])
                        if prev_var is None
                        else ((bvar, prev_var, var), tab)
                    )
                return factors
            vals = sorted({min(a, b) for a in prev_vals for b in x})
            index = {v: n for n, v in enumerate(vals)}
            nv = self._new(len(vals))
            ind = np.zeros((len(prev_vals), len(x), len(vals)), dtype=int)
            for a_i, a in enumerate(prev_vals):
                for b_i, b in enumerate(x):
                    ind[a_i, b_i, index[min(a, b)]] = 1
            tab = self._table(ind.tolist()) if self.exact else ind.astype(float)
            factors.append(
                ((var, nv), tab[0]) if prev_var is None else ((prev_var, var, nv), tab)
            )
            prev_var, prev_vals = nv, vals
        return prev_var, prev_vals, factors

    # -- readers -------------------------------------------------------------------------------
    def _unary(self, base: dict[int, list], qvar: int | None):
        out = []
        for i in self.objs:
            weights = base[i]
            if qvar is None:
                out.append(((self.ovar[i],), self._table(weights)))
                continue
            rows = [list(weights)]
            for q in self.sweeps:
                rows.append(
                    [
                        wt if not self.w.h[i, rep, q] else 0
                        for wt, (rep, _) in zip(weights, self.w.classes[i])
                    ]
                )
            out.append(((qvar, self.ovar[i]), self._table(rows)))
        return out

    def prior(self):
        return {i: [wt for _, wt in self.w.classes[i]] for i in self.objs}

    def marginals(self):
        """Historical object marginals (unnormalized; one common scale per object)."""
        base = self.prior()
        touched = {v for vs, _ in self.hist for v in vs}
        out = {}
        for i in self.objs:
            if self.ovar[i] not in touched:
                out[i] = list(base[i])
                continue
            factors = self._unary(base, None) + self.hist
            allv, t, _ = eliminate(factors, self.dims, {self.ovar[i]}, self.exact)
            out[i] = list(np.asarray(t).reshape(-1))
        return out

    def _base(self, reader, marg):
        return self.prior() if reader == "joint" else marg

    def prefix_tables(self, reader: str, marg, arrivals):
        """Unnormalized masses M[r, t]: r=0 total, r>=1 sweep clear; t = 0..T received returns."""
        T = len(arrivals)
        qvar = self._new(1 + len(self.sweeps))
        pvar = self._new(T + 1)
        factors = self._unary(self._base(reader, marg), qvar)
        if reader == "joint":
            factors += self.hist
        position = {j: (k, z) for k, (j, z) in enumerate(arrivals)}
        for slot, on in self.future_beams:
            if slot not in position:
                continue
            k, z = position[slot]
            rows = [None if t <= k else self.law[z] for t in range(T + 1)]
            factors += self._beam(self.w.pre + slot, on, rows=rows, bvar=pvar)
        allv, t, largest = eliminate(factors, self.dims, {qvar, pvar}, self.exact)
        t = np.asarray(t)
        if pvar not in allv:
            t = np.stack([t] * (T + 1), axis=-1) if t.ndim else t
            allv = allv + [pvar]
        return np.transpose(t, [allv.index(qvar), allv.index(pvar)]), largest

    def signature_tables(self, reader: str, marg, sweeps=None, limit=None):
        """T[r, s_1..s_k] over the depth signatures of all declared future slots in the component;
        r = 0 is the total mass and r >= 1 the clear mass of the r-th sweep in `sweeps`."""
        sweeps = self.sweeps if sweeps is None else sweeps
        saved, self.sweeps = self.sweeps, sweeps
        try:
            qvar = self._new(1 + len(sweeps))
            factors = self._unary(self._base(reader, marg), qvar)
        finally:
            self.sweeps = saved
        if reader == "joint":
            factors += self.hist
        slots = []
        for slot, on in self.future_beams:
            var, values, fs = self._beam(self.w.pre + slot, on, rows=None)
            factors += fs
            slots.append((slot, var, values))
        keep = [qvar] + [v for _, v, _ in slots]
        allv, t, largest = eliminate(factors, self.dims, set(keep), self.exact, limit)
        t = np.asarray(t).reshape([self.dims[v] for v in allv])
        return np.transpose(t, [allv.index(v) for v in keep]), slots, largest

    def signature_space(self):
        """Size of the dense product space of future-slot depths (an upper bound on reachable signatures)."""
        size = 1
        for slot, on in self.future_beams:
            reach = {int(self.w.bg[self.w.pre + slot])}
            for i in on:
                reach |= set(self._depths(i, self.w.pre + slot))
            size *= len(reach)
        return size


def evaluate_window(w: Window, law_name: str, exact: bool = False):
    """Clear probabilities for both readers, every sweep and every prefix (t = 0..T)."""
    import time

    hist_law, law = LAWS[law_name](True), LAWS[law_name](False)
    if exact:
        hist_law, law = exact_rows(hist_law), exact_rows(law)
    T = len(w.arr)
    one = Fraction(1) if exact else 1.0
    clear = {r: [[one] * w.nq for _ in range(T + 1)] for r in ("joint", "projected")}
    info = dict(
        components=0,
        largest_component=0,
        largest_table=0,
        signature_space=0,
        joint_update_s=0.0,
        marginal_s=0.0,
        projected_update_s=0.0,
    )
    for objs in w.components:
        comp = Component(w, objs, (hist_law, law), exact)
        if not comp.sweeps:
            continue
        info["components"] += 1
        info["largest_component"] = max(info["largest_component"], len(objs))
        info["signature_space"] += (1 + len(comp.sweeps)) * comp.signature_space()
        s0 = time.perf_counter()
        Mj, lj = comp.prefix_tables("joint", None, w.arr)
        s1 = time.perf_counter()
        marg = comp.marginals()
        s2 = time.perf_counter()
        Mp, lp = comp.prefix_tables("projected", marg, w.arr)
        s3 = time.perf_counter()
        info["joint_update_s"] += s1 - s0
        info["marginal_s"] += s2 - s1
        info["projected_update_s"] += s3 - s2
        info["largest_table"] = max(info["largest_table"], lj, lp)
        for reader, M in (("joint", Mj), ("projected", Mp)):
            for t in range(T + 1):
                den = M[0, t]
                for r, q in enumerate(comp.sweeps, start=1):
                    val = Fraction(M[r, t], den) if exact else M[r, t] / den
                    clear[reader][t][q] = clear[reader][t][q] * val
    return clear, info


def contract_signature(T, slots, prefix, law):
    """Contract T[r, s_1..s_k] with the likelihood of received (slot, bin) pairs -> vector over r."""
    seen = dict(prefix)
    res = T
    for slot, _, values in reversed(slots):
        if slot in seen:
            row = law[seen[slot]]
            vec = np.array([row[v] for v in values], dtype=res.dtype)
        else:
            vec = np.ones(len(values), dtype=res.dtype)
        res = np.tensordot(res, vec, axes=([res.ndim - 1], [0]))
    return res


def hull_cutoffs(x, y):
    """Proposition 8 cutoffs for points (x_s, y_s): t_R is the least x on the convex hull with y >= 0,
    t_H the greatest x with y <= 0 (+inf / -inf when the set is empty)."""
    from scipy.spatial import ConvexHull, QhullError

    pts = np.unique(np.column_stack([x, y]), axis=0)
    if len(pts) > 3:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except QhullError:
            try:
                pts = pts[ConvexHull(pts, qhull_options="QJ").vertices]
            except QhullError:
                pass
    px, py = pts[:, 0], pts[:, 1]
    up, lo = py >= 0, py <= 0
    t_r = px[up].min() if up.any() else np.inf
    t_h = px[lo].max() if lo.any() else -np.inf
    neg, pos = py < 0, py > 0
    if neg.any() and pos.any():
        a, b = np.nonzero(neg)[0], np.nonzero(pos)[0]
        xa, ya = px[a][:, None], py[a][:, None]
        xb, yb = px[b][None, :], py[b][None, :]
        cross = xa + (xb - xa) * (-ya) / (yb - ya)
        t_r = min(t_r, cross.min())
        t_h = max(t_h, cross.max())
    return float(t_r), float(t_h)

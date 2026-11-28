"""Independent numerical verification of the paper's propositions, worked examples and constants.

Each check recomputes a statement in the paper from its definitions, using exact
rational arithmetic where the paper states exact values and randomized tests for the
general propositions.  Prints one JSON record; a failed check raises AssertionError.
"""

import itertools
import json
import random
import sys
from fractions import Fraction as F
from pathlib import Path
from math import isclose, sqrt

import numpy as np
from scipy.optimize import linprog

OUT = {}


def record(name, **kw):
    OUT[name] = kw


# ---------------------------------------------------------------- range laws
def road_kernel(eps, scale_m):
    b = np.arange(121)
    dens = np.exp(-np.abs(b[:, None] - b[None, :]) * 0.5 / scale_m)
    return (1 - eps) * dens / dens.sum(axis=0) + eps / 121


NOM = road_kernel(0.25, 0.75)
FIT = road_kernel(0.20, 0.50)


def max_contrast(K):
    return float((K.max(axis=1) / K.min(axis=1)).max())


def check_kernels():
    assert np.allclose(NOM.sum(axis=0), 1, atol=1e-13)
    refl = max(
        abs(NOM[z, c] - NOM[120 - z, 120 - c]) for z in range(121) for c in range(121)
    )
    assert refl < 1e-15
    cn, cf = max_contrast(NOM), max_contrast(FIT)
    assert round(cn, 3) == 177.630, cn
    assert round(cf, 2) == 306.95, cf
    record("kernel_contrast", nominal=cn, fitted=cf, reflection_max_error=refl)


# ---------------------------------------------------------------- Proposition 1
def check_reachable():
    n, f, g = 20, 60, 100
    K = NOM
    u = K[n, n] / K[n, g]
    assert round(u, 4) == 117.7092, u
    out = {}
    for z, rz_paper, risk_paper in [
        (20, 0.00849551, 0.983294),
        (60, 13855.44, 0.00849490),
    ]:
        rz = K[z, f] * K[120 - z, f] / (K[z, n] * K[120 - z, n])
        # reflection: product of an orientation's two likelihoods is equal for depth n and g
        assert isclose(K[z, n] * K[120 - z, n], K[z, g] * K[120 - z, g], rel_tol=1e-12)
        # brute force over the four worlds with two opposite orientations used twice
        w = {}
        for a, b in itertools.product((0, 1), repeat=2):
            lik = 1.0
            for orient in (
                0,
                1,
            ):  # orientation 0 meets A at n then B at f; orientation 1 the reverse
                first = (
                    (n if a else (f if b else g))
                    if orient == 0
                    else (n if b else (f if a else g))
                )
                # each orientation is used twice: once with reading z and once with 120 - z
                lik *= K[z, first] * K[120 - z, first]
            w[(a, b)] = 0.25 * lik
        tot = sum(w.values())
        pa = (w[1, 0] + w[1, 1]) / tot
        pb = (w[0, 1] + w[1, 1]) / tot
        assert abs(pa - 0.5) < 1e-12 and abs(pb - 0.5) < 1e-12
        post = {k: v * (K[n, n] if k[0] else K[n, g]) for k, v in w.items()}
        risk = (post[0, 1] + post[1, 1]) / sum(post.values())
        closed = (rz + u) / ((1 + rz) * (1 + u))
        assert isclose(risk, closed, rel_tol=1e-9)
        assert isclose(rz, rz_paper, rel_tol=5e-6), (rz, rz_paper)
        assert isclose(risk, risk_paper, rel_tol=5e-6), (risk, risk_paper)
        out[z] = dict(r_z=rz, risk=risk)
    # contrast-controlled family threshold
    r0 = 9 + 4 * sqrt(5)
    assert isclose(2 * r0 / (1 + r0) ** 2, 0.1, rel_tol=1e-12)
    assert round(2 * 385 / 386**2, 5) == 0.00517
    record(
        "proposition_reachable",
        u=u,
        **{f"z{k}": v for k, v in out.items()},
        contrast_threshold=r0,
    )


# ---------------------------------------------------------------- Proposition 3 identity
def check_contrast(trials=2000):
    rng = random.Random(1)
    for _ in range(trials):
        a, b = F(rng.randint(1, 99), 100), F(rng.randint(1, 99), 100)
        lo, hi = max(F(0), a + b - 1), min(a, b)
        t = lo + (hi - lo) * F(rng.randint(1, 99), 100)
        k0, k1 = F(rng.randint(1, 50)), F(rng.randint(1, 50))
        D = (1 - a) * k0 + a * k1
        R = ((b - t) * k0 + t * k1) / D
        assert R - b == (t - a * b) * (k1 - k0) / D
    record("proposition_contrast", trials=trials)


# ---------------------------------------------------------------- forest figure and path sign
def forest_figure():
    def risk(first_ray_used, hit):
        num = den = F(0)
        for a, b, c in itertools.product((0, 1), repeat=3):
            pr = F(1, 2) * F(1, 2) * (F(1, 40) if c else F(39, 40))
            l1 = (13 if (a == 0 and b == 1) else 1) if first_ray_used else 1
            l2 = 13 if (b == 0 and c == 1) else 1
            lp = (13 if a else 1) if hit else 1
            w = pr * l1 * l2 * lp
            den += w
            num += w * c
        return num / den

    vals = [float(risk(1, 0)), float(risk(1, 1)), float(risk(0, 0)), float(risk(0, 1))]
    assert [round(100 * v, 1) for v in vals] == [6.0, 11.8, 15.2, 15.2], vals
    assert vals[0] <= 0.1 < vals[1] and vals[2] > 0.1 and vals[3] > 0.1
    record("forest_figure", risks=vals)


def random_chain_test(trials=300):
    """Binary first-return chains: sign rule (Prop. 4) and attenuation bound (Cor. 5)."""
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(trials):
        m = rng.integers(3, 6)  # objects on a path X0 - X1 - ... - X(m-1)
        prior = rng.uniform(0.05, 0.95, m)
        tables, gammas = [], []
        for e in range(m - 1):  # one shared ray per edge: nearer X_e, farther X_e+1
            k0, kf, kn = rng.uniform(
                0.05, 1, 3
            )  # likelihood at background, far-only, near
            tables.append(np.array([[k0, kf], [kn, kn]]))
            gammas.append(k0 / kf)
        worlds = np.array(list(itertools.product((0, 1), repeat=m)))
        w = np.prod(np.where(worlds == 1, prior, 1 - prior), axis=1)
        for e, T in enumerate(tables):
            w = w * T[worlds[:, e], worlds[:, e + 1]]
        w /= w.sum()
        A, B = worlds[:, 0], worlds[:, -1]
        a, b, t = (w * A).sum(), (w * B).sum(), (w * A * B).sum()
        cov = t - a * b
        sign = np.prod(np.sign(np.array(gammas) - 1))
        assert np.sign(cov) == sign or abs(cov) < 1e-15
        k0, k1 = rng.uniform(0.05, 1, 2)
        D = (1 - a) * k0 + a * k1
        shift = abs(cov * (k1 - k0) / D)
        kappa = np.prod([abs(sqrt(g) - 1) / (sqrt(g) + 1) for g in gammas])
        bound = sqrt(a * (1 - a) * b * (1 - b)) * abs(k1 - k0) / D * kappa
        assert shift <= bound * (1 + 1e-12) + 1e-15
        worst = max(worst, shift / bound if bound > 0 else 0)
    record("forest_sign_and_attenuation", trials=trials, max_shift_over_bound=worst)


def random_categorical_tv(trials=300):
    """Finite-mode path bound (Cor. 5, second display) on random positive chains."""
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(trials):
        m, k = rng.integers(2, 5), rng.integers(2, 5)
        unary = [rng.uniform(0.1, 1, k) for _ in range(m)]
        pair = [rng.uniform(0.05, 1, (k, k)) for _ in range(m - 1)]
        worlds = np.array(list(itertools.product(range(k), repeat=m)))
        w = np.ones(len(worlds))
        for i in range(m):
            w *= unary[i][worlds[:, i]]
        for e in range(m - 1):
            w *= pair[e][worlds[:, e], worlds[:, e + 1]]
        w /= w.sum()
        event = rng.random(k) < 0.5
        if not event.any():
            event[0] = True
        C = event[worlds[:, -1]]
        ell = rng.uniform(0.05, 1, k)
        b = (w * C).sum()
        w2 = w * ell[worlds[:, 0]]
        w2 /= w2.sum()
        R = (w2 * C).sum()
        mu = np.bincount(worlds[:, 0], weights=w, minlength=k)
        mu2 = np.bincount(worlds[:, 0], weights=w2, minlength=k)
        tv = 0.5 * abs(mu2 - mu).sum()
        h = 1.0
        for P in pair:
            d = max(
                abs(np.log(P[i, j] * P[i2, j2] / (P[i, j2] * P[i2, j])))
                for i in range(k)
                for i2 in range(k)
                for j in range(k)
                for j2 in range(k)
            )
            h *= np.tanh(d / 4)
        kap = (sqrt(ell.max() / ell.min()) - 1) / (sqrt(ell.max() / ell.min()) + 1)
        assert abs(R - b) <= tv * h * (1 + 1e-10) + 1e-15
        assert tv <= kap * (1 + 1e-12) + 1e-15
        worst = max(worst, abs(R - b) / (tv * h) if tv * h > 0 else 0)
    record("categorical_path_tv", trials=trials, max_shift_over_bound=worst)


# ---------------------------------------------------------------- Proposition 6 / Algorithm 2
def sharp_alg(mu, ell, b, H):
    mu, ell = np.asarray(mu, float), np.asarray(ell, float)
    D = (mu * ell).sum()
    if H == 0:
        return b, b
    lo_s, hi_s = max(0.0, (b + H - 1) / H), min(1.0, b / H)
    order = np.argsort(ell)

    def fill(target, idx):
        f = np.zeros_like(mu)
        rem = target
        for i in idx:
            take = min(mu[i], rem)
            f[i] = take
            rem -= take
            if rem <= 0:
                break
        return b + H * (f * (ell / D - 1)).sum()

    smin = min(max(mu[ell < D].sum(), lo_s), hi_s)
    smax = min(max(mu[ell > D].sum(), lo_s), hi_s)
    return fill(smin, order), fill(smax, order[::-1])


def sharp_lp(mu, ell, b, H):
    k = len(mu)
    nu = mu * ell / (mu * ell).sum()
    res = []
    for sgn in (1, -1):
        A_ub, b_ub = [], []
        for i in range(k):
            for j in range(k):
                if i != j:
                    row = np.zeros(k)
                    row[i], row[j] = 1, -1
                    A_ub.append(row)
                    b_ub.append(H)
        r = linprog(
            sgn * nu,
            A_ub=A_ub or None,
            b_ub=b_ub or None,
            A_eq=[mu],
            b_eq=[b],
            bounds=[(0, 1)] * k,
            method="highs",
        )
        assert r.status == 0
        res.append(sgn * r.fun)
    return res[0], res[1]


def check_sharp(trials=2000):
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(trials):
        k = rng.integers(2, 7)
        mu = rng.dirichlet(np.ones(k))
        ell = rng.uniform(0.01, 1, k)
        b = rng.uniform(0.001, 0.999)
        H = rng.choice([rng.uniform(0, 1), 1.0, rng.uniform(0, 0.2)])
        a = sharp_alg(mu, ell, b, H)
        l = sharp_lp(mu, ell, b, H)
        worst = max(worst, abs(a[0] - l[0]), abs(a[1] - l[1]))
        assert worst < 1e-7, (mu, ell, b, H, a, l)
        nu = mu * ell / (mu * ell).sum()
        tv = 0.5 * abs(nu - mu).sum()
        assert a[0] >= b - H * tv - 1e-9 and a[1] <= b + H * tv + 1e-9
    record("sharp_interval_algorithm_vs_lp", trials=trials, max_abs_error=worst)


# ---------------------------------------------------------------- constructed examples
def constructed_three_mode():
    # rays along +x from (0,0) and (-1,1); A at x=2 or 6 spans both; B at x=4 on the first ray only
    K1 = {
        2: F(1, 5),
        4: F(1, 5),
        8: F(1, 5),
        9: F(1, 5),
        3: F(2, 5),
        6: F(4, 5),
        7: F(4, 5),
    }
    pa = [F(310), F(93), F(8)]
    pb = [F(23), F(1)]
    posA = [None, 2, 6]
    w = {}
    for i in range(3):
        for j in range(2):
            depths = [d for d in (posA[i], 4 if j else None) if d is not None]
            first = min(depths) if depths else 8
            w[i, j] = pa[i] * pb[j] * K1[first]
    tot = sum(w.values())
    mu = [sum(w[i, j] for j in range(2)) / tot for i in range(3)]
    b = sum(w[i, 1] for i in range(3)) / tot
    assert mu == [F(10, 14), F(3, 14), F(1, 14)] and b == F(137, 3472), (mu, b)
    t = [w[i, 1] / (w[i, 0] + w[i, 1]) for i in range(3)]
    assert t == [F(1, 24), F(1, 24), F(1, 93)], t
    # second ray origin at x=-1: A at 2 or 6 -> distance 3 or 7, background 9
    ell2 = [K1[9], K1[3], K1[7]]
    assert ell2 == [F(1, 5), F(2, 5), F(4, 5)]  # weights (1,2,4)
    # path coefficient: kappa of the largest 2x2 cross ratio of the 3x2 likelihood table
    Phi = [[K1[8], K1[4]], [K1[2], K1[2]], [K1[6], K1[4]]]
    cr = []
    for i, i2 in itertools.combinations(range(3), 2):
        r = Phi[i][0] * Phi[i2][1] / (Phi[i][1] * Phi[i2][0])
        cr.append(max(r, 1 / r))
    R = max(cr)
    Hf = (sqrt(R) - 1) / (sqrt(R) + 1)
    assert isclose(Hf, 1 / 3, rel_tol=1e-12), Hf
    H = F(1, 3)
    out = {}
    for z, lv in (("read1", ell2), ("read0", [1 - x for x in ell2])):
        D = sum(m * l for m, l in zip(mu, lv))
        nu = [m * l / D for m, l in zip(mu, lv)]
        actual = sum(n_ * t_ for n_, t_ in zip(nu, t))
        lo_f, hi_f = sharp_alg(
            [float(x) for x in mu], [float(x) for x in lv], float(b), 1.0
        )
        lo_h, hi_h = sharp_alg(
            [float(x) for x in mu], [float(x) for x in lv], float(b), 1 / 3
        )
        tv = sum(abs(n_ - m) for n_, m in zip(nu, mu)) / 2
        out[z] = dict(
            actual=float(actual),
            frechet_hi=hi_f,
            joint_hi=hi_h,
            path_tv_hi=float(b + H * tv),
        )
    r1 = out["read1"]
    assert out["read1"]["actual"] == float(F(11, 310))
    assert isclose(r1["frechet_hi"], 137 / 1240, rel_tol=1e-9), r1
    assert isclose(r1["path_tv_hi"], 55 / 496, rel_tol=1e-9), r1
    assert isclose(r1["joint_hi"], 659 / 7440, rel_tol=1e-9), r1
    assert isclose(out["read0"]["joint_hi"], 137 / 3100, rel_tol=1e-9), out["read0"]
    assert out["read0"]["joint_hi"] <= 0.1, out["read0"]
    osc = float(max(t) - min(t))
    assert round(osc, 5) == 0.03091 and round(1 / 3 / osc, 2) == 10.78
    hi_osc = max(
        float(b)
        + osc
        * float(
            sum(
                abs(n_ - m)
                for n_, m in zip(
                    [
                        m * l / sum(mm * ll for mm, ll in zip(mu, lv))
                        for m, l in zip(mu, lv)
                    ],
                    mu,
                )
            )
            / 2
        )
        for lv in (ell2, [1 - x for x in ell2])
    )
    assert round(hi_osc, 5) == 0.04608, hi_osc
    record(
        "constructed_three_mode",
        **out,
        oscillation=osc,
        largest_upper_with_oscillation=hi_osc,
        read0_joint_hi_vs_paper=[out["read0"]["joint_hi"], 137 / 3100],
    )


def constructed_road_kernel():
    K = NOM
    depthsA = [None, 33, 36]
    w = {}
    # choose the A prior so that the stored marginal is (1,34,13)/48 under B odds 1/49
    pb = [49 / 50, 1 / 50]
    lik = {}
    for i in range(3):
        for j in range(2):
            ds = [d for d in (depthsA[i], 35 if j else None) if d is not None]
            lik[i, j] = K[43, min(ds) if ds else 38]
    target = np.array([1, 34, 13]) / 48
    marg_lik = np.array([sum(pb[j] * lik[i, j] for j in range(2)) for i in range(3)])
    pa = target / marg_lik
    pa /= pa.sum()
    for i in range(3):
        for j in range(2):
            w[i, j] = pa[i] * pb[j] * lik[i, j]
    tot = sum(w.values())
    mu = np.array([w[i, 0] + w[i, 1] for i in range(3)]) / tot
    assert np.allclose(mu, target)
    b = sum(w[i, 1] for i in range(3)) / tot
    t = np.array([w[i, 1] / (w[i, 0] + w[i, 1]) for i in range(3)])
    Phi = np.array([[lik[i, j] for j in range(2)] for i in range(3)])
    d = max(
        abs(np.log(Phi[i, 0] * Phi[i2, 1] / (Phi[i, 1] * Phi[i2, 0])))
        for i, i2 in itertools.combinations(range(3), 2)
    )
    H = np.tanh(d / 4)
    assert 0.290 < H < 0.291, H
    Hr = 0.291
    # later parallel ray one bin farther back: A at 34/37, background 39
    cnt = dict(joint=0, marg=0, path=0, either=0)
    largest_exact = largest_osc = 0
    osc = t.max() - t.min()
    for z in range(121):
        ell = np.array([K[z, 39], K[z, 34], K[z, 37]])
        nu = mu * ell / (mu * ell).sum()
        actual = nu @ t
        hi_m = sharp_alg(mu, ell, b, 1.0)[1]
        hi_j = sharp_alg(mu, ell, b, Hr)[1]
        tv = 0.5 * abs(nu - mu).sum()
        hi_p = b + Hr * tv
        hi_o = b + osc * tv
        if z == 39:
            at39 = dict(marg=hi_m, path=hi_p, joint=hi_j, exact=actual)
        cnt["joint"] += hi_j <= 0.1
        cnt["marg"] += hi_m <= 0.1
        cnt["path"] += hi_p <= 0.1
        cnt["either"] += (hi_m <= 0.1) or (hi_p <= 0.1)
        largest_exact = max(largest_exact, actual)
        largest_osc = max(largest_osc, hi_o)
    paper39 = dict(marg=0.14683, path=0.15214, joint=0.07504, exact=0.01476)
    for k, v in paper39.items():
        assert round(at39[k], 5) == v, (k, at39[k], v)
    assert cnt == dict(joint=121, marg=117, path=115, either=117), cnt
    assert (
        round(osc, 5) == 0.01386
        and round(largest_osc, 5) == 0.02472
        and round(largest_exact, 5) == 0.01972
    )
    record(
        "constructed_road_kernel",
        H=H,
        at_bin39=at39,
        certified_counts=cnt,
        oscillation=osc,
        largest_upper_with_oscillation=largest_osc,
        largest_exact=largest_exact,
    )


# ---------------------------------------------------------------- score hull figure
def score_hull():
    p = {(0, 0): F(11, 20), (0, 1): F(1, 20), (1, 0): F(1, 20), (1, 1): F(7, 20)}
    tau = F(1, 10)
    a = p[1, 0] + p[1, 1]
    bb = p[0, 1] + p[1, 1]
    pt = {
        (i, j): (a if i else 1 - a) * (bb if j else 1 - bb)
        for i in (0, 1)
        for j in (0, 1)
    }
    sig = {"bg": [(0, 0)], "B": [(0, 1)], "A": [(1, 0), (1, 1)]}
    pts = {}
    for s, ws in sig.items():
        ps = sum(pt[w] for w in ws)
        x = sum(pt[w] * w[1] for w in ws) / ps
        y = (sum(p[w] * w[1] for w in ws) - tau * sum(p[w] for w in ws)) / ps
        pts[s] = (x, y)

    def cross(P, Q):
        (x1, y1), (x2, y2) = P, Q
        return x1 + (x2 - x1) * (-y1) / (y2 - y1)

    tR = cross(pts["bg"], pts["A"])
    tH = cross(pts["bg"], pts["B"])
    assert tR == F(11, 167) and tH == F(22, 49), (tR, tH)
    record(
        "score_hull_figure",
        t_R=str(tR),
        t_H=str(tH),
        vertices={k: [str(v[0]), str(v[1])] for k, v in pts.items()},
    )


# ---------------------------------------------------------------- Proposition 9 reduction
def hardness_reduction(trials=120):
    rng = random.Random(5)
    tau = F(1, 10)
    sat_seen = unsat_seen = 0
    for _ in range(trials):
        nv = rng.randint(2, 3) if _ % 2 else rng.randint(2, 4)
        clauses = []
        dense = _ % 2 == 1  # alternate sparse and dense formulas so both answers occur
        for _ in range(rng.randint(10, 16) if dense else rng.randint(2, 7)):
            vs = rng.sample(range(nv), min(3, nv))
            clauses.append([(v, rng.random() < 0.5) for v in vs])
        clauses.append([(nv, True)])  # fresh variable forced true
        d = nv + 1
        coef = {}
        for cl in clauses:  # violated iff every literal false
            for subset in itertools.product((0, 1), repeat=len(cl)):
                c = F(1)
                sig = ["n"] * d
                for use, (v, pos) in zip(subset, cl):
                    falsifying = 0 if pos else 1
                    if use:
                        sig[v] = falsifying
                    else:
                        c *= F(-1, 2)
                key = tuple(sig)
                coef[key] = coef.get(key, 0) + c
        key0 = tuple(["n"] * d)
        coef[key0] = coef.get(key0, 0) - F(1, 4)
        coef = {k: v for k, v in coef.items() if v != 0}
        modes = list(coef)
        N = len(modes)
        lam = tau / (2 * N * max(abs(v) for v in coef.values()))
        mu = F(1, N)
        P1 = {s: tau * mu + lam * coef[s] for s in modes}
        assert all(0 < P1[s] < mu for s in modes)

        def K(z, s):
            return F(1, 2) if s == "n" else (F(3, 4) if z == s else F(1, 4))

        pB = sum(P1.values())
        assert pB > tau

        def joint_release(prefix):
            sm = F(0)
            for s in modes:
                v = F(1)
                for j, z in enumerate(prefix):
                    v *= K(z, s[j])
                sm += (P1[s] - tau * mu) * v
            return sm <= 0

        disagree = False
        for i in range(d + 1):
            for pre in itertools.product((0, 1), repeat=i):
                if joint_release(pre):  # projected always holds
                    disagree = True
        sat = any(
            all(any((x[v] == 1) == pos for v, pos in cl) for cl in clauses)
            for x in itertools.product((0, 1), repeat=d)
        )
        assert disagree == sat
        sat_seen += sat
        unsat_seen += not sat
    record(
        "hardness_reduction",
        trials=trials,
        satisfiable=sat_seen,
        unsatisfiable=unsat_seen,
    )


# ---------------------------------------------------------------- precision section formula
def precision_shift(trials=200):
    rng = random.Random(9)
    for _ in range(trials):
        x, y = F(rng.randint(-40, 40), 1000), F(rng.randint(-40, 40), 1000)
        r = F(rng.randint(2, 500))
        a, b = F(1, 2) + x, F(1, 2) + y
        w = {
            (0, 0): (1 - a) * (1 - b),
            (0, 1): (1 - a) * b * r,
            (1, 0): a * (1 - b) * r,
            (1, 1): a * b,
        }
        pa = (w[1, 0] + w[1, 1]) / sum(w.values())
        g = (r - 1) / (r + 1)
        assert pa - a == -g * y * (1 - 4 * x * x) / (1 - 4 * g * x * y)
        risk2 = None
    # limiting future-risk gap at the symmetric prior
    r = F(385)
    assert F(1, 2) - 2 * r / (1 + r) ** 2 > F(484, 1000)
    record("precision_marginal_shift", trials=trials)


def main(dest=None):
    for fn in (
        check_kernels,
        check_reachable,
        check_contrast,
        forest_figure,
        random_chain_test,
        random_categorical_tv,
        check_sharp,
        constructed_three_mode,
        constructed_road_kernel,
        score_hull,
        hardness_reduction,
        precision_shift,
    ):
        fn()
    text = json.dumps(OUT, indent=1, default=str)
    print(text)
    if dest:
        output = Path(dest)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])

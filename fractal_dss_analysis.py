"""
Supplementary code S1 (revised)
A Mandelbrot lens on the friend-enemy distinction and boundary sensitivity in
decision support systems.

Reproduces every number, table and figure of the revised manuscript.
  Part A  Mandelbrot simulation: E1 (boundary sensitivity, with sensitivity to the
          perturbation size and the iteration budget), distance certification,
          E1b (uncertainty exponent, with bootstrap intervals and a finite-budget
          check), E2 (iteration budget), E3 (three-zone deferral rule)
  Part B  UCI "Predict Students' Dropout and Academic Success": E4-E6, trajectory
          re-crossings, sensitivity to L / learning rate / number of iterations,
          comparison with margin, calibrated-probability, conformal and
          ensemble-disagreement deferral (risk-coverage curves, AURC with
          bootstrap intervals), incremental value of escape time over the margin,
          paired two-case example, alternative training target including Enrolled
  Part C  Kaggle "ChatGPT sentiment analysis" tweets: E7 with near-duplicate
          control, sensitivity and baseline comparison

Usage:
  python fractal_dss_analysis.py A <output_dir>
  python fractal_dss_analysis.py B <output_dir> <dropout.csv>
  python fractal_dss_analysis.py C <output_dir> <chatgpt_tweets.csv>
  python fractal_dss_analysis.py W <output_dir>            (workflow diagram)

Conventions (aligned with the manuscript):
  escape_time returns n*(c) in {1, ..., N} for an orbit that escapes within the
  budget N and N + 1 (standing for "not escaped within N") otherwise, so a point
  escaping exactly at iteration N is an escaping point (Eq 4). A case is included
  ("friend") under budget N if and only if n*(c) > N (strict inequality).
Random seeds are fixed; see README for versions and data identifiers.
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, FancyBboxPatch
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

DARK, ORANGE, GREY, RED, BLUE = "#1b2a41", "#e08a2c", "#bdbdbd", "#b03a2e", "#3b6ea8"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def pct(v):
    return f"{v:.2f}%" if v < 1 else f"{v:.1f}%"


def save_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)


# =============================================================================
# Shared helpers
# =============================================================================
def escape_time(c, nmax):
    """n*(c) of Eq (4): first n <= nmax with |z_n| > 2; nmax + 1 if no escape."""
    c = np.asarray(c, dtype=np.complex128)
    out = np.full(c.size, nmax + 1, dtype=np.int32)
    idx = np.arange(c.size)
    cc = c.ravel().copy()
    z = np.zeros_like(cc)
    for k in range(1, nmax + 1):
        z = z * z + cc
        esc = (z.real * z.real + z.imag * z.imag) > 4.0
        if esc.any():
            out[idx[esc]] = k
            keep = ~esc
            idx, z, cc = idx[keep], z[keep], cc[keep]
            if idx.size == 0:
                break
    return out.reshape(c.shape)


def distance_bounds(c, max_iter, R=1e10):
    """Lower and upper bounds on dist(c, M) for escaping c (Eq 7).

    Iterates z_{n+1} = z_n^2 + c and z'_{n+1} = 2 z_n z'_n + 1 (Eq 6) until |z_n| > R.
    G(c) ~ 2^-n ln|z_n| (Eq 5) and |grad G(c)| ~ |z'_n| / (2^n |z_n|).
    The bounds are sinh G / (2 e^G |grad G|) < dist(c, M) < 2 sinh G / |grad G|.
    Points that do not reach R within max_iter, or whose derivative overflows,
    receive 0 (not certified).
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    lower = np.zeros(c.size); upper = np.zeros(c.size)
    zf = np.zeros(c.size, np.complex128); dzf = np.zeros(c.size, np.complex128)
    nf = np.zeros(c.size, np.int64); done = np.zeros(c.size, bool)
    idx = np.arange(c.size); cc = c.copy()
    z = np.zeros_like(cc); dz = np.zeros_like(cc)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, max_iter + 1):
            dz = 2 * z * dz + 1
            z = z * z + cc
            out = np.abs(z) > R
            if out.any():
                ii = idx[out]
                zf[ii], dzf[ii], nf[ii], done[ii] = z[out], dz[out], k, True
                keep = ~out
                idx, z, dz, cc = idx[keep], z[keep], dz[keep], cc[keep]
                if idx.size == 0:
                    break
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        az, adz = np.abs(zf), np.abs(dzf)
        G = np.ldexp(np.log(az), -nf.astype(np.int32))
        ratio = az * np.log(az) / adz                      # = G / |grad G|
        shg = np.where(G > 1e-12, np.sinh(G) / np.where(G > 0, G, 1), 1.0)
        lo = shg * ratio / (2 * np.exp(G))
        hi = 2 * shg * ratio
    bad = ~done | ~np.isfinite(lo) | ~np.isfinite(hi)
    lo[bad] = 0.0; hi[bad] = 0.0
    return lo, hi


def decision_escape_time(F, L):
    """T(x) of Eq (15): first n after which |F_m| >= L for all m >= n; N_B + 1 if never."""
    ok = np.abs(F) >= L
    suffix = np.flip(np.cumprod(np.flip(ok, 1), 1), 1).astype(bool)
    NB = F.shape[1]
    return np.where(suffix.any(1), suffix.argmax(1) + 1, NB + 1)


def first_crossing(F, L):
    ok = np.abs(F) >= L
    return np.where(ok.any(1), ok.argmax(1) + 1, F.shape[1] + 1)


def n_crossings(F, L):
    ok = (np.abs(F) >= L).astype(np.int8)
    return np.abs(np.diff(ok, axis=1)).sum(1)


def staged(model, X, NB):
    return np.vstack(list(model.staged_decision_function(X))).reshape(NB, -1).T


def risk_coverage(err, order):
    """Risk (error rate) of the k most confident cases, k = 1..n, for a confidence order."""
    e = err[order]
    k = np.arange(1, e.size + 1)
    return k / e.size, np.cumsum(e) / k


def aurc(err, order):
    return float(risk_coverage(err, order)[1].mean())


def order_by(primary, secondary=None):
    """Indices sorted from most to least confident: ascending primary, then descending secondary."""
    if secondary is None:
        return np.argsort(primary, kind="stable")
    return np.lexsort((-secondary, primary))


def boot_aurc_diff(err, scores, B=1000, seed=0):
    """Bootstrap 95% intervals for AURC of each score and for differences vs the first."""
    rng = np.random.default_rng(seed)
    names = list(scores)
    base = {k: aurc(err, order_by(*scores[k])) for k in names}
    draws = {k: [] for k in names}
    n = err.size
    for _ in range(B):
        ii = rng.integers(0, n, n)
        for k in names:
            prim, sec = scores[k]
            draws[k].append(aurc(err[ii], order_by(prim[ii], None if sec is None else sec[ii])))
    out = {}
    ref = np.array(draws[names[0]])
    for k in names:
        d = np.array(draws[k])
        out[k] = dict(aurc=base[k], ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                      diff_vs_first=float(base[k] - base[names[0]]),
                      diff_ci=[float(np.percentile(d - ref, 2.5)), float(np.percentile(d - ref, 97.5))])
    return out


def ece(p, y, bins=10):
    conf = np.maximum(p, 1 - p); pred = (p >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1); e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf >= a) & ((conf < b) if b < 1 else (conf <= b))
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def spearman_ci(x, y, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    r = stats.spearmanr(x, y)
    bs = []
    for _ in range(B):
        ii = rng.integers(0, x.size, x.size)
        bs.append(stats.spearmanr(x[ii], y[ii])[0])
    return dict(rho=float(r[0]), p=float(r[1]), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])


def cramers_v(table):
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.sum(); k = min(table.shape) - 1
    return dict(chi2=float(chi2), dof=int(dof), p=float(p), cramers_v=float(np.sqrt(chi2 / (n * k))))


def wilson(k, n):
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959964; ph = k / n
    den = 1 + z * z / n; cen = (ph + z * z / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [float(cen - half), float(cen + half)]


def lr_test_incremental(err, margin, T, NB):
    """Does escape time add information about err beyond the final margin? (likelihood-ratio test)."""
    X1 = np.column_stack([np.log(margin + 1e-6)])
    never = (T > NB).astype(float)
    X2 = np.column_stack([np.log(margin + 1e-6), np.minimum(T, NB) / NB, never])
    m1 = LogisticRegression(C=np.inf, max_iter=2000).fit(X1, err)
    m2 = LogisticRegression(C=np.inf, max_iter=2000).fit(X2, err)
    p1 = np.clip(m1.predict_proba(X1)[:, 1], 1e-12, 1 - 1e-12)
    p2 = np.clip(m2.predict_proba(X2)[:, 1], 1e-12, 1 - 1e-12)
    ll1 = np.sum(err * np.log(p1) + (1 - err) * np.log(1 - p1))
    ll2 = np.sum(err * np.log(p2) + (1 - err) * np.log(1 - p2))
    lr = 2 * (ll2 - ll1)
    return dict(lr=float(lr), df=2, p=float(stats.chi2.sf(lr, 2)),
                auc_margin=float(roc_auc_score(err, p1)), auc_margin_T=float(roc_auc_score(err, p2)))


def bands_for(NB):
    return [(1, NB // 12, f"1-{NB // 12}"), (NB // 12 + 1, NB // 3, f"{NB // 12 + 1}-{NB // 3}"),
            (NB // 3 + 1, NB, f"{NB // 3 + 1}-{NB}"), (NB + 1, NB + 1, "never")]


def band_table(T, err, flip, T_hold, NB):
    rows = []
    for a, b, lab in bands_for(NB):
        s = (T >= a) & (T <= b)
        h = (T_hold >= a) & (T_hold <= b)
        rows.append(dict(band=lab, lo=a, hi=b, n=int(s.sum()), share=float(s.mean()),
                         error=float(err[s].mean()) if s.any() else float("nan"),
                         error_ci=wilson(int(err[s].sum()), int(s.sum())),
                         flip=float(flip[s].mean()) if s.any() else float("nan"),
                         holdout_n=int(h.sum()), holdout_share=float(h.mean())))
    return rows


def trajectory_figure(F, T, rows, NB, L, path, ylab, hold_label, flag_lab, clear_lab):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), dpi=300, gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    srng = np.random.default_rng(5)
    cols = [GREY, "#8c8c8c", ORANGE, RED]
    for k, r in enumerate(rows):
        pool = np.where((T >= r["lo"]) & (T <= r["hi"]))[0]
        if pool.size == 0:
            continue
        for j, i in enumerate(srng.choice(pool, min(10, pool.size), replace=False)):
            ax.plot(np.arange(1, NB + 1), F[i], color=cols[k], lw=0.8,
                    label=f"$T$: {r['band']}" if j == 0 else None)
    ax.axhline(L, color=DARK, ls="--", lw=0.8); ax.axhline(-L, color=DARK, ls="--", lw=0.8)
    ax.text(NB * 0.98, L + 0.25, flag_lab, ha="right", fontsize=7)
    ax.text(NB * 0.98, -L - 0.7, clear_lab, ha="right", fontsize=7)
    ax.set_xlabel("Boosting iteration $n$"); ax.set_ylabel(ylab)
    ax.set_title("(a) Decision trajectories", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2)
    ax = axs[1]
    xb = np.arange(len(rows)); w = 0.27
    ax.bar(xb - w, [100 * r["error"] for r in rows], w, color=DARK, label="Error rate")
    ax.bar(xb, [100 * r["flip"] for r in rows], w, color=ORANGE, label="Mean flip rate")
    ax.bar(xb + w, [100 * r["holdout_share"] for r in rows], w, color=GREY, label=hold_label)
    ax.set_xticks(xb); ax.set_xticklabels([r["band"] for r in rows])
    ax.set_xlabel("Decision escape time $T(x)$"); ax.set_ylabel("Per cent")
    ax.set_title("(b) Error, instability and hold-out share", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# =============================================================================
# PART A - Mandelbrot simulation
# =============================================================================
def part_A(OUT):
    RES = {}
    rng = np.random.default_rng(20261021)
    NMAX, N, K, EPS = 1000, 200_000, 8, 1e-3
    c0 = rng.uniform(-2, 1, N) + 1j * rng.uniform(-1.5, 1.5, N)
    pert_dirs = [rng.uniform(0, 2 * np.pi, N) for _ in range(K)]

    def flips_for(eps, nmax, n_base):
        b = n_base > nmax; f = np.zeros(N)
        for ang in pert_dirs:
            f += (escape_time(c0 + eps * np.exp(1j * ang), nmax) > nmax) != b
        return f / K

    def bands_mand(nmax):
        return [(1, 3, "1-3"), (4, 10, "4-10"), (11, 50, "11-50"), (51, nmax, f"51-{nmax}"),
                (nmax + 1, nmax + 1, "bounded")]

    n0 = escape_time(c0, NMAX)
    b0 = n0 > NMAX
    phi = flips_for(EPS, NMAX, n0)
    RES["E1_bands"] = [dict(band=l, n=int(((n0 >= a) & (n0 <= b)).sum()),
                            share=float(((n0 >= a) & (n0 <= b)).mean()),
                            flip=float(phi[(n0 >= a) & (n0 <= b)].mean()),
                            any_flip=float((phi[(n0 >= a) & (n0 <= b)] > 0).mean()))
                       for a, b, l in bands_mand(NMAX)]
    RES["E1_overall_flip"] = float(phi.mean())
    RES["E1_escaped_exactly_at_budget"] = int((n0 == NMAX).sum())

    # sensitivity of E1 to perturbation size and budget
    RES["E1_sensitivity"] = []
    for eps, nmax in [(1e-2, 1000), (1e-4, 1000), (1e-3, 500), (1e-3, 2000)]:
        nb = n0 if nmax == NMAX else escape_time(c0, nmax)
        ph = flips_for(eps, nmax, nb)
        bt = bands_mand(nmax)
        RES["E1_sensitivity"].append(dict(eps=eps, nmax=nmax, overall=float(ph.mean()), bands=[
            dict(band=l, share=float(((nb >= a) & (nb <= b)).mean()),
                 flip=float(ph[(nb >= a) & (nb <= b)].mean())) for a, b, l in bt]))

    # distance certification (exterior = escaped within budget)
    ext = ~b0
    lo, hi = distance_bounds(c0[ext], NMAX + 60)
    LO = np.zeros(N); HI = np.zeros(N); LO[ext] = lo; HI[ext] = hi
    cert = ext & (LO > EPS)
    RES["DE"] = dict(exterior_n=int(ext.sum()), exterior_share=float(ext.mean()),
                     certified_n=int(cert.sum()),
                     certified_share_of_exterior=float(cert.sum() / ext.sum()),
                     flips_among_certified=int((phi[cert] > 0).sum()),
                     flip_rate_uncertified_exterior=float(phi[ext & ~cert].mean()),
                     any_flip_uncertified_exterior=float((phi[ext & ~cert] > 0).mean()),
                     not_reaching_R_or_overflow=int((ext & (LO == 0)).sum()),
                     escape_radius=1e10)
    d_mid = np.sqrt(np.clip(LO, 1e-300, None) * np.clip(HI, 1e-300, None))
    m = ext & (LO > 0) & (n0 > 3)
    rho_d, p_d = stats.spearmanr(np.log10(d_mid[m]), n0[m])
    RES["DE_spearman"] = dict(rho=float(rho_d), p=float(p_d), n=int(m.sum()))

    # E1b uncertainty exponent with bootstrap and finite-budget check
    ue_rng = np.random.default_rng(99)
    NU = 400_000
    cu = ue_rng.uniform(-2, 1, NU) + 1j * ue_rng.uniform(-1.5, 1.5, NU)
    EPS_GRID = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
    dirs = [ue_rng.uniform(0, 2 * np.pi, NU) for _ in EPS_GRID]
    RES["UE"] = {}
    for nmax in (1000, 5000):
        bu = escape_time(cu, nmax) > nmax
        IND = np.zeros((len(EPS_GRID), NU), bool)
        for j, e in enumerate(EPS_GRID):
            IND[j] = (escape_time(cu + e * np.exp(1j * dirs[j]), nmax) > nmax) != bu
        f = IND.mean(1)
        le = np.log10(EPS_GRID)
        def slopes(ff):
            return (stats.linregress(le[:3], np.log10(ff[:3])).slope,
                    stats.linregress(le[-3:], np.log10(ff[-3:])).slope,
                    stats.linregress(le, np.log10(ff)).slope)
        a_c, a_f, a_all = slopes(f)
        brng = np.random.default_rng(1234); bs = []
        for _ in range(400):
            w = brng.poisson(1.0, NU).astype(float)
            fb = (IND * w).sum(1) / w.sum()
            bs.append(slopes(fb))
        bs = np.array(bs)
        ci = lambda col: [float(np.percentile(bs[:, col], 2.5)), float(np.percentile(bs[:, col], 97.5))]
        RES["UE"][str(nmax)] = dict(eps=EPS_GRID, f=f.tolist(), events=IND.sum(1).tolist(), n=NU,
                                    alpha_coarse=float(a_c), alpha_coarse_ci=ci(0),
                                    alpha_fine=float(a_f), alpha_fine_ci=ci(1),
                                    alpha_all=float(a_all), alpha_all_ci=ci(2),
                                    local_slopes=[float((np.log10(f[j + 1]) - np.log10(f[j])) / (le[j + 1] - le[j]))
                                                  for j in range(len(f) - 1)])

    # E2 iteration budget with strict inclusion n* > N
    REF = 5000
    nref = escape_time(c0[:50_000], REF)
    bref = nref > REF
    RES["E2_ref_member_share"] = float(bref.mean())
    RES["E2"] = []
    for nm in [10, 20, 50, 100, 250, 500, 1000, 2000]:
        inc = nref > nm
        RES["E2"].append(dict(nmax=nm, member_share=float(inc.mean()),
                              premature_all=float((inc & ~bref).mean()),
                              premature_included=float((inc & ~bref).sum() / inc.sum())))
    # previous (non-strict) convention, for the reproducibility note
    nref_old = np.where(nref > REF, REF, nref)
    RES["E2_old_convention"] = []
    for nm in [10, 20, 50, 100, 250, 500, 1000, 2000]:
        inc = nref_old >= nm; bo = nref_old == REF
        RES["E2_old_convention"].append(dict(nmax=nm, premature_included=float((inc & ~bo).sum() / inc.sum())))

    # E3 three-zone rule
    probe_rng = np.random.default_rng(7)
    probe = np.zeros(N, bool)
    idx = np.where(b0)[0]
    for _ in range(4):
        cp = c0[idx] + 2 * EPS * np.exp(1j * probe_rng.uniform(0, 2 * np.pi, idx.size))
        probe[idx] |= escape_time(cp, NMAX) <= NMAX
    mass = phi.sum()
    RES["E3"] = []
    for use_probe in [False, True]:
        for tau in [10, 20, 50, 100]:
            d = ((n0 > tau) & (n0 <= NMAX)) | (probe if use_probe else False)
            RES["E3"].append(dict(probe=use_probe, tau=tau, deferred=float(d.mean()),
                                  captured=float(phi[d].sum() / mass),
                                  auto_flip=float(phi[~d].mean())))
    RES["E3_probe_share"] = float(probe.mean())
    RES["E3_escape_only_vs_probe_mass"] = dict(
        exterior_mass_share=float(phi[ext].sum() / mass), interior_mass_share=float(phi[b0].sum() / mass))

    # ---- figures ----
    W1 = 1000
    C1 = np.linspace(-2, 1, W1)[None, :] + 1j * np.linspace(-1.5, 1.5, W1)[:, None]
    G1 = escape_time(C1, 500).astype(float)
    img = np.ma.masked_where(G1 > 500, np.log(G1))
    cm1 = plt.get_cmap("hot_r").copy(); cm1.set_bad("black")
    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=300)
    im = ax.imshow(img, extent=[-2, 1, -1.5, 1.5], origin="lower", cmap=cm1, vmin=0, vmax=np.log(120))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    tk = [1, 2, 3, 5, 10, 20, 50, 100]
    cb.set_ticks(np.log(tk)); cb.set_ticklabels([str(t) for t in tk])
    cb.set_label("Escape time $n^*(c)$ (iterations; black: not escaped within $N$ = 500)")
    ax.set_xlabel("Re(c)"); ax.set_ylabel("Im(c)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_escape_image.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.5), dpi=300)
    vals = [100 * r["flip"] for r in RES["E1_bands"]]
    ax.bar(range(5), vals, color=[GREY, GREY, GREY, ORANGE, DARK])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, pct(v), ha="center", fontsize=8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["1-3\n(fast escape)", "4-10", "11-50", f"51-{NMAX}\n(slow escape)", "not escaped\nwithin $N$"])
    ax.set_ylabel("Mean flip rate $\\bar{\\varphi}$ (%)")
    ax.set_xlabel("Escape-time band $n^*(c)$ (iterations)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_flip_bands.png"); plt.close(fig)

    sub = np.where(m)[0][:12000]
    fl = phi[sub] > 0
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), dpi=300)
    ax = axs[0]
    ax.scatter(d_mid[sub][~fl], n0[sub][~fl], s=2, color=GREY, alpha=0.5, label="Stable under perturbation")
    ax.scatter(d_mid[sub][fl], n0[sub][fl], s=6, color=ORANGE, label="Classification reversed")
    ax.axvline(EPS, color=RED, ls="--", lw=1)
    ax.text(EPS * 1.3, 500, r"$\varepsilon=10^{-3}$", color=RED, fontsize=7.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Distance to the set, dist$(c, M)$ (geometric mean of bounds)")
    ax.set_ylabel("Escape time $n^*(c)$")
    ax.set_title(f"(a) Escape time vs. distance (Spearman $\\rho$ = {rho_d:.2f})", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.5, loc="lower left", frameon=True, framealpha=0.9)
    ax = axs[1]
    for nmax, col, mk in [("1000", DARK, "o"), ("5000", ORANGE, "s")]:
        ue = RES["UE"][nmax]
        ax.loglog(ue["eps"], ue["f"], mk, color=col, ms=4,
                  label=f"$N$ = {int(nmax):,}: $\\alpha_c$ = {ue['alpha_coarse']:.2f}, $\\alpha_f$ = {ue['alpha_fine']:.2f}")
    ax.set_xlabel(r"Perturbation size $\varepsilon$")
    ax.set_ylabel(r"Share of reversed classifications $f(\varepsilon)$")
    ax.set_title("(b) Scale dependence of $f(\\varepsilon)$", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_distance_exponent.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.3), dpi=300)
    x = [r["nmax"] for r in RES["E2"]]; y = [100 * r["premature_included"] for r in RES["E2"]]
    ax.plot(x, y, marker="o", color=DARK)
    for xi, yi in zip(x, y):
        ax.annotate(pct(yi), (xi, yi), textcoords="offset points", xytext=(4, 6), fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("Iteration budget $N$ (log scale)")
    ax.set_ylabel("Premature inclusions $\\pi(N)$ (%)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_budget.png"); plt.close(fig)

    W = 900
    C = np.linspace(-2, 1, W)[None, :] + 1j * np.linspace(-1.5, 1.5, W)[:, None]
    Gm = escape_time(C, 500)
    zones = np.where(Gm > 500, 2, np.where(Gm > 20, 1, 0))
    fig, ax = plt.subplots(figsize=(6.0, 5.7), dpi=300)
    ax.imshow(zones, extent=[-2, 1, -1.5, 1.5], origin="lower",
              cmap=ListedColormap(["#d9d9d9", ORANGE, DARK]), interpolation="nearest")
    ax.set_xlabel("Re(c)"); ax.set_ylabel("Im(c)")
    ax.legend(handles=[Patch(color=DARK, label="Zone A: automated inclusion"),
                       Patch(color=ORANGE, label="Zone B: deferral to human review"),
                       Patch(color="#d9d9d9", label="Zone C: automated exclusion")],
              loc="lower left", fontsize=7, framealpha=0.95)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_zones.png"); plt.close(fig)
    save_json(RES, f"{OUT}/results_A.json")
    return RES


# =============================================================================
# PART B - Student dropout early-warning DSS
# =============================================================================
def load_students(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.replace("﻿", "").strip() for c in df.columns]
    return df


def crossfit_gbm(X, y, NB, lr, folds, perturb=None, Xhold=None, seed_pert=11, n_pert=20):
    """Out-of-fold staged scores, perturbation flip rates and hold-out scores (final model)."""
    F = np.zeros((len(y), NB)); FLIP = np.zeros(len(y))
    prng = np.random.default_rng(seed_pert)
    GB = dict(n_estimators=NB, learning_rate=lr, max_depth=3, random_state=0)
    for tr, te in folds:
        mdl = GradientBoostingClassifier(**GB).fit(X.iloc[tr], y[tr])
        F[te] = staged(mdl, X.iloc[te], NB)
        if perturb is not None:
            base = np.sign(F[te, -1])
            for _ in range(n_pert):
                FLIP[te] += np.sign(mdl.decision_function(perturb(X.iloc[te], prng))) != base
    FLIP /= max(n_pert, 1)
    Fh = None
    if Xhold is not None:
        full = GradientBoostingClassifier(**GB).fit(X, y)
        Fh = staged(full, Xhold, NB)
    return F, FLIP, Fh


def part_B(OUT, path):
    RES = {}
    df = load_students(path)
    feat = [c for c in df.columns if c != "Target"]
    enrol_only = [c for c in feat if "Curricular units" not in c]
    sem1 = enrol_only + [c for c in feat if "1st sem" in c]
    cont = [c for c in feat if df[c].nunique() > 15]
    RES["data"] = dict(n=int(len(df)), classes=df["Target"].value_counts().to_dict(),
                       n_features=len(feat), n_continuous=len(cont), continuous=cont)
    DG = df[df["Target"] != "Enrolled"].reset_index(drop=True)
    EN = df[df["Target"] == "Enrolled"].reset_index(drop=True)
    y = (DG["Target"] == "Dropout").astype(int).values
    sd = DG[cont].std().values

    def perturb(X, prng):
        Xp = X.copy()
        Xp[cont] = Xp[cont].values + prng.normal(0, 0.1, (len(X), len(cont))) * sd
        return Xp

    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(DG, y))
    L = np.log(4)
    main_cfg = (0.05, 300)

    # ---- sensitivity grid (includes the main configuration) ----
    RES["sensitivity"] = []
    store = {}
    for lr in (0.05, 0.1):
        for NB in (150, 300, 600):
            F, FLIP, FE = crossfit_gbm(DG[feat], y, NB, lr, folds, perturb, EN[feat])
            err = ((F[:, -1] > 0).astype(int) != y).astype(float)
            store[(lr, NB)] = (F, FLIP, FE, err)
            for Lname, Lv in (("ln3", np.log(3)), ("ln4", np.log(4)), ("ln9", np.log(9))):
                T = decision_escape_time(F, Lv); TE = decision_escape_time(FE, Lv)
                slow = T > NB // 3; slowE = TE > NB // 3
                mg = np.abs(F[:, -1])
                RES["sensitivity"].append(dict(
                    lr=lr, NB=NB, L=Lname, auc=float(roc_auc_score(y, F[:, -1])), acc=float(1 - err.mean()),
                    never=float((T > NB).mean()), slow_or_never=float(slow.mean()),
                    holdout_slow_or_never=float(slowE.mean()),
                    concentration_ratio=float(slowE.mean() / max(slow.mean(), 1e-9)),
                    rho_T_flip=float(stats.spearmanr(T, FLIP)[0]), rho_T_err=float(stats.spearmanr(T, err)[0]),
                    err_slow=float(err[slow].mean()), err_fast=float(err[~slow].mean()),
                    aurc_T=aurc(err, order_by(T, mg)), aurc_margin=aurc(err, order_by(-mg))))

    F, FLIP, FE, err = store[main_cfg]
    NB = main_cfg[1]
    T = decision_escape_time(F, L); TE = decision_escape_time(FE, L)
    mg = np.abs(F[:, -1])
    RES["main"] = dict(lr=main_cfg[0], NB=NB, L="ln4", auc=float(roc_auc_score(y, F[:, -1])),
                       acc=float(1 - err.mean()), n_decided=int(len(y)), n_enrolled=int(len(EN)))
    RES["E4"] = band_table(T, err, FLIP, TE, NB)
    RES["E4_spearman_T_flip"] = spearman_ci(T, FLIP)
    RES["E4_spearman_T_err"] = spearman_ci(T, err)
    cnt = np.array([[((T >= a) & (T <= b)).sum() for a, b, _ in bands_for(NB)],
                    [((TE >= a) & (TE <= b)).sum() for a, b, _ in bands_for(NB)]])
    RES["E4_chi2_enrolled_vs_decided"] = cramers_v(cnt)
    sl, slE = (T > NB // 3), (TE > NB // 3)
    RES["E4_slow_or_never"] = dict(decided=float(sl.mean()), enrolled=float(slE.mean()),
                                   ratio=float(slE.mean() / sl.mean()),
                                   decided_ci=wilson(int(sl.sum()), sl.size), enrolled_ci=wilson(int(slE.sum()), slE.size))
    fast, slowb = T <= NB // 12, T > NB
    RES["E4_effect"] = dict(err_never=float(err[slowb].mean()), err_fast=float(err[fast].mean()),
                            risk_ratio=float(err[slowb].mean() / err[fast].mean()),
                            flip_ratio=float(FLIP[slowb].mean() / FLIP[fast].mean()))

    # re-crossings and the "remains outside" requirement
    ncr = n_crossings(F, L); Tf = first_crossing(F, L)
    RES["recrossing"] = dict(share_ever_outside=float((Tf <= NB).mean()),
                             share_more_than_one_crossing=float((ncr > 1).mean()),
                             share_T_differs_from_first=float((Tf != T).mean()),
                             mean_crossings=float(ncr.mean()),
                             rho_Tfirst_flip=float(stats.spearmanr(Tf, FLIP)[0]),
                             rho_Tfirst_err=float(stats.spearmanr(Tf, err)[0]),
                             rho_T_Tfirst=float(stats.spearmanr(T, Tf)[0]))

    # incremental value of T over the final margin
    RES["incremental_err"] = lr_test_incremental(err, mg, T, NB)
    RES["incremental_flip"] = lr_test_incremental((FLIP > 0).astype(float), mg, T, NB)
    dec = pd.qcut(mg, 10, labels=False, duplicates="drop")
    rows = []
    for q in np.unique(dec):
        s = dec == q
        a, b = s & (T > NB // 3), s & (T <= NB // 3)
        if a.sum() >= 10 and b.sum() >= 10:
            rows.append(dict(decile=int(q), n_slow=int(a.sum()), n_fast=int(b.sum()),
                             flip_slow=float(FLIP[a].mean()), flip_fast=float(FLIP[b].mean()),
                             err_slow=float(err[a].mean()), err_fast=float(err[b].mean())))
    RES["within_margin_deciles"] = rows

    # paired two-case example: similar final margin, different trajectories
    best = None
    cand = np.where((mg > 1.5) & (mg < 3.0))[0]
    for i in cand[T[cand] <= NB // 12]:
        close = cand[(np.abs(mg[cand] - mg[i]) < 0.02) & (T[cand] > NB // 2) & (np.sign(F[cand, -1]) == np.sign(F[i, -1]))]
        for j in close:
            gap = T[j] - T[i]
            if best is None or gap > best[2]:
                best = (i, j, gap)
    if best:
        i, j, _ = best
        RES["two_case"] = dict(fast=dict(idx=int(i), T=int(T[i]), margin=float(mg[i]), crossings=int(ncr[i]),
                                         flip=float(FLIP[i]), y=int(y[i]), pred=int(F[i, -1] > 0)),
                               slow=dict(idx=int(j), T=int(T[j]), margin=float(mg[j]), crossings=int(ncr[j]),
                                         flip=float(FLIP[j]), y=int(y[j]), pred=int(F[j, -1] > 0)))
        fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=300)
        ax.plot(np.arange(1, NB + 1), F[i], color=DARK, lw=1.4, label=f"Student A: $T$ = {T[i]}, final margin {mg[i]:.2f}")
        ax.plot(np.arange(1, NB + 1), F[j], color=ORANGE, lw=1.4, label=f"Student B: $T$ = {T[j]}, final margin {mg[j]:.2f}")
        ax.axhline(L, color=GREY, ls="--", lw=0.8); ax.axhline(-L, color=GREY, ls="--", lw=0.8)
        ax.set_xlabel("Boosting iteration $n$"); ax.set_ylabel("Dropout score $F_n(x)$")
        ax.legend(fontsize=7, frameon=False, loc="best")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig_two_case.png"); plt.close(fig)

    # E5 evidence budget
    RES["E5"] = []
    for key, cols, lab in [("enrol", enrol_only, "Enrolment data only"), ("sem1", sem1, "+ 1st semester"),
                           ("full", feat, "+ 2nd semester")]:
        o = np.zeros(len(y))
        for tr, te in folds:
            mk = GradientBoostingClassifier(n_estimators=NB, learning_rate=0.05, max_depth=3, random_state=0)
            mk.fit(DG.loc[tr, cols], y[tr]); o[te] = mk.decision_function(DG.loc[te, cols])
        p_ = (o > 0).astype(int); inc = p_ == 0
        RES["E5"].append(dict(stage=lab, auc=float(roc_auc_score(y, o)), acc=float((p_ == y).mean()),
                              not_flagged=float(inc.mean()), false_inclusion=float(y[inc].mean()),
                              missed_dropouts=float(((p_ == 0) & (y == 1)).sum() / (y == 1).sum())))
    RES["E5_boost"] = []
    for nb in [5, 10, 25, 50, 100, 300]:
        p_ = (F[:, nb - 1] > 0).astype(int); inc = p_ == 0
        RES["E5_boost"].append(dict(n=nb, acc=float((p_ == y).mean()), not_flagged=float(inc.mean()),
                                    false_inclusion=float(y[inc].mean())))

    # E6 deferral (main model) vs margin at equal deferral share
    boot = np.random.default_rng(3)
    RES["E6"] = []
    for tau in [25, 50, 100]:
        d = T > tau
        thr = np.quantile(mg, d.mean()); dm = mg < thr
        bs = [1 - err[~d][boot.integers(0, (~d).sum(), (~d).sum())].mean() for _ in range(2000)]
        RES["E6"].append(dict(tau=tau, deferred=float(d.mean()), auto_acc=float(1 - err[~d].mean()),
                              auto_acc_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                              deferred_acc=float(1 - err[d].mean()),
                              flip_captured=float(FLIP[d].sum() / FLIP.sum()),
                              margin_auto_acc=float(1 - err[~dm].mean()),
                              margin_flip_captured=float(FLIP[dm].sum() / FLIP.sum()),
                              enrolled_deferred=float((TE > tau).mean())))

    # calibration of the raw scores
    p_raw = 1 / (1 + np.exp(-F[:, -1]))
    conf_band = mg >= L
    RES["calibration_raw"] = dict(ece=ece(p_raw, y), brier=float(brier_score_loss(y, p_raw)),
                                  nominal_min_conf_outside_band=0.8,
                                  observed_acc_outside_band=float(1 - err[conf_band].mean()),
                                  share_outside_band=float(conf_band.mean()),
                                  observed_acc_inside_band=float(1 - err[~conf_band].mean()))

    # ---- pipeline B: same model class, 80/20 split of each training fold for calibration ----
    nB = len(y)
    FB = np.zeros((nB, NB)); pcal = np.zeros(nB); ens_sd = np.zeros(nB)
    conf_sets = {a: np.zeros((nB, 2), bool) for a in (0.05, 0.10, 0.20)}
    GB = dict(n_estimators=NB, learning_rate=0.05, max_depth=3, random_state=0)
    for k, (tr, te) in enumerate(folds):
        tr_p, tr_c = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=k)
        mdl = GradientBoostingClassifier(**GB).fit(DG.loc[tr_p, feat], y[tr_p])
        FB[te] = staged(mdl, DG.loc[te, feat], NB)
        fc = mdl.decision_function(DG.loc[tr_c, feat])
        platt = LogisticRegression().fit(fc.reshape(-1, 1), y[tr_c])
        pc_cal = platt.predict_proba(fc.reshape(-1, 1))[:, 1]
        pcal[te] = platt.predict_proba(FB[te, -1].reshape(-1, 1))[:, 1]
        s_cal = 1 - np.where(y[tr_c] == 1, pc_cal, 1 - pc_cal)
        ncal = s_cal.size
        for a in conf_sets:
            q = np.quantile(s_cal, min(1, np.ceil((ncal + 1) * (1 - a)) / ncal), method="higher")
            conf_sets[a][te, 1] = (1 - pcal[te]) <= q
            conf_sets[a][te, 0] = pcal[te] <= q
        members = []
        brng = np.random.default_rng(100 + k)
        for b in range(5):
            bi = brng.choice(tr_p, tr_p.size, replace=True)
            mb = GradientBoostingClassifier(**GB).fit(DG.loc[bi, feat], y[bi])
            members.append(1 / (1 + np.exp(-mb.decision_function(DG.loc[te, feat]))))
        ens_sd[te] = np.std(np.vstack(members), axis=0)
    errB = ((FB[:, -1] > 0).astype(int) != y).astype(float)
    TB = decision_escape_time(FB, L); mB = np.abs(FB[:, -1])
    confB = np.maximum(pcal, 1 - pcal)
    errCal = ((pcal >= 0.5).astype(int) != y).astype(float)
    scores = {"escape_time": (TB, mB), "margin": (-mB, None)}
    RES["baselines"] = dict(auc=float(roc_auc_score(y, FB[:, -1])), acc=float(1 - errB.mean()),
                            calibrated=dict(ece=ece(pcal, y), brier=float(brier_score_loss(y, pcal)),
                                            ece_raw=ece(1 / (1 + np.exp(-FB[:, -1])), y)),
                            aurc=boot_aurc_diff(errB, {"escape_time": (TB, mB), "margin": (-mB, None),
                                                       "calibrated_confidence": (-confB, None),
                                                       "ensemble_disagreement": (ens_sd, mB)}, B=1000))
    RES["baselines"]["conformal"] = []
    for a, S in conf_sets.items():
        single = S.sum(1) == 1
        predc = np.where(S[:, 1] & ~S[:, 0], 1, 0)
        cover = np.where(y == 1, S[:, 1], S[:, 0]).mean()
        RES["baselines"]["conformal"].append(dict(alpha=a, coverage=float(cover), deferred=float(1 - single.mean()),
                                                  singleton_acc=float((predc[single] == y[single]).mean())))
    # risk-coverage curves for the figure
    curves = {}
    for nm, (pr, se) in {"Escape time $T(x)$": (TB, mB), "Final margin $|F_N|$": (-mB, None),
                         "Calibrated confidence": (-confB, None), "Ensemble disagreement": (ens_sd, mB)}.items():
        cov, risk = risk_coverage(errB, order_by(pr, se))
        curves[nm] = (cov, risk)
    RES["_curves"] = {k: dict(cov=v[0][::10].tolist(), risk=v[1][::10].tolist()) for k, v in curves.items()}
    RES["_conformal_points"] = [(1 - r["deferred"], 1 - r["singleton_acc"]) for r in RES["baselines"]["conformal"]]

    # alternative training target: Dropout vs (Graduate + Enrolled)
    y2 = (df["Target"] == "Dropout").astype(int).values
    folds2 = list(StratifiedKFold(5, shuffle=True, random_state=0).split(df, y2))
    F2, _, _ = crossfit_gbm(df[feat], y2, NB, 0.05, folds2, None)
    err2 = ((F2[:, -1] > 0).astype(int) != y2).astype(float)
    T2 = decision_escape_time(F2, L)
    isE = (df["Target"] == "Enrolled").values
    rows2 = []
    for a, b, lab in bands_for(NB):
        s = (T2 >= a) & (T2 <= b)
        rows2.append(dict(band=lab, share=float(s.mean()), error=float(err2[s].mean()) if s.any() else float("nan"),
                          enrolled_share=float(s[isE].mean())))
    RES["alt_target"] = dict(auc=float(roc_auc_score(y2, F2[:, -1])), acc=float(1 - err2.mean()), bands=rows2,
                             rho_T_err=float(stats.spearmanr(T2, err2)[0]),
                             slow_or_never_enrolled=float((T2[isE] > NB // 3).mean()),
                             slow_or_never_others=float((T2[~isE] > NB // 3).mean()))

    trajectory_figure(F, T, RES["E4"], NB, L, f"{OUT}/fig_students.png", "Dropout score $F_n(x)$",
                      "Share of Enrolled students", "$+L$: flag", "$-L$: clear")
    save_json(RES, f"{OUT}/results_B.json")
    return RES


# =============================================================================
# PART C - Tweets about ChatGPT (sentiment as a stand-in for friend/enemy framing)
# =============================================================================
def part_C(OUT, path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    RES = {}
    tw = pd.read_csv(path)
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"https?://\S+|@\w+|&amp;|#", " ", str(s))).strip().lower()
    nearkey = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", re.sub(r"^rt\s+", "", s))).strip()
    tw["text"] = tw["tweets"].map(clean)
    n_raw = len(tw)
    tw = tw[tw["text"].str.split().str.len() >= 3]
    n_short = n_raw - len(tw)
    n_before = len(tw)
    tw = tw.drop_duplicates("text")
    n_exact = n_before - len(tw)
    tw["key"] = tw["text"].map(nearkey)
    n_b2 = len(tw)
    tw = tw.drop_duplicates("key").reset_index(drop=True)
    n_near = n_b2 - len(tw)
    RES["data"] = dict(n_raw=n_raw, removed_short=int(n_short), removed_exact_dup=int(n_exact),
                       removed_normalised_dup=int(n_near), n_clean=int(len(tw)),
                       labels=tw["labels"].value_counts().to_dict())
    pol = tw[tw["labels"] != "neutral"].sample(20000, random_state=0).reset_index(drop=True)
    neu = tw[tw["labels"] == "neutral"].sample(5000, random_state=0).reset_index(drop=True)
    y = (pol["labels"] == "bad").values.astype(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(pol, y))
    L = np.log(4)
    trng = np.random.default_rng(13)

    def drop_one(t):
        w = t.split()
        if len(w) < 2:
            return t
        del w[trng.integers(len(w))]
        return " ".join(w)

    def vec_fit(texts):
        return TfidfVectorizer(min_df=5, max_features=5000, ngram_range=(1, 2)).fit(texts)

    # near-duplicate check across folds (vectorizer fitted on the training fold only)
    maxsim = np.zeros(len(pol))
    for tr, te in folds:
        vec = vec_fit(pol.loc[tr, "text"])
        Xtr = vec.transform(pol.loc[tr, "text"]); Xte = vec.transform(pol.loc[te, "text"])
        for s0 in range(0, len(te), 500):
            S = (Xte[s0:s0 + 500] @ Xtr.T).toarray()
            maxsim[te[s0:s0 + 500]] = S.max(1)
    RES["near_dup_check"] = dict(share_ge_0_9=float((maxsim >= 0.9).mean()), share_ge_0_8=float((maxsim >= 0.8).mean()),
                                 median=float(np.median(maxsim)))

    def run(lr, NB, with_flip=True):
        F = np.zeros((len(pol), NB)); FL = np.zeros(len(pol))
        GB = dict(n_estimators=NB, learning_rate=lr, max_depth=3, random_state=0)
        for tr, te in folds:
            vec = vec_fit(pol.loc[tr, "text"])
            mdl = GradientBoostingClassifier(**GB).fit(vec.transform(pol.loc[tr, "text"]), y[tr])
            F[te] = staged(mdl, vec.transform(pol.loc[te, "text"]), NB)
            if with_flip:
                base = np.sign(F[te, -1])
                for _ in range(10):
                    FL[te] += np.sign(mdl.decision_function(vec.transform(pol.loc[te, "text"].map(drop_one)))) != base
        FL /= 10
        vec = vec_fit(pol["text"])
        full = GradientBoostingClassifier(**GB).fit(vec.transform(pol["text"]), y)
        Fn = staged(full, vec.transform(neu["text"]), NB)
        return F, FL, Fn

    store = {}
    RES["sensitivity"] = []
    for lr, NB in [(0.1, 300), (0.05, 300), (0.1, 150), (0.1, 600)]:
        F, FL, Fn = run(lr, NB)
        err = ((F[:, -1] > 0).astype(int) != y).astype(float)
        store[(lr, NB)] = (F, FL, Fn, err)
        for Lname, Lv in (("ln3", np.log(3)), ("ln4", np.log(4)), ("ln9", np.log(9))):
            T = decision_escape_time(F, Lv); Tn = decision_escape_time(Fn, Lv)
            slow = T > NB // 3; slowN = Tn > NB // 3; mg = np.abs(F[:, -1])
            RES["sensitivity"].append(dict(
                lr=lr, NB=NB, L=Lname, auc=float(roc_auc_score(y, F[:, -1])), acc=float(1 - err.mean()),
                never=float((T > NB).mean()), slow_or_never=float(slow.mean()),
                holdout_slow_or_never=float(slowN.mean()),
                concentration_ratio=float(slowN.mean() / max(slow.mean(), 1e-9)),
                rho_T_flip=float(stats.spearmanr(T, FL)[0]), rho_T_err=float(stats.spearmanr(T, err)[0]),
                err_slow=float(err[slow].mean()), err_fast=float(err[~slow].mean()) if (~slow).any() else float("nan"),
                aurc_T=aurc(err, order_by(T, mg)), aurc_margin=aurc(err, order_by(-mg))))

    F, FL, Fn, err = store[(0.1, 300)]
    NB = 300
    T = decision_escape_time(F, L); Tn = decision_escape_time(Fn, L); mg = np.abs(F[:, -1])
    RES["main"] = dict(lr=0.1, NB=NB, auc=float(roc_auc_score(y, F[:, -1])), acc=float(1 - err.mean()),
                       n_polar=int(len(y)), n_neutral=int(len(neu)), n_bad=int(y.sum()), n_good=int((1 - y).sum()))
    RES["E7"] = band_table(T, err, FL, Tn, NB)
    RES["E7_spearman_T_flip"] = spearman_ci(T, FL)
    RES["E7_spearman_T_err"] = spearman_ci(T, err)
    cnt = np.array([[((T >= a) & (T <= b)).sum() for a, b, _ in bands_for(NB)],
                    [((Tn >= a) & (Tn <= b)).sum() for a, b, _ in bands_for(NB)]])
    RES["E7_chi2_neutral_vs_polar"] = cramers_v(cnt)
    RES["E7_mean_abs_score"] = dict(polar=float(mg.mean()), neutral=float(np.abs(Fn[:, -1]).mean()))
    keep = maxsim < 0.9
    RES["E7_excluding_near_dups"] = dict(n=int(keep.sum()), auc=float(roc_auc_score(y[keep], F[keep, -1])),
                                         rho_T_err=float(stats.spearmanr(T[keep], err[keep])[0]),
                                         rho_T_flip=float(stats.spearmanr(T[keep], FL[keep])[0]))
    ncr = n_crossings(F, L); Tf = first_crossing(F, L)
    RES["recrossing"] = dict(share_ever_outside=float((Tf <= NB).mean()),
                             share_more_than_one_crossing=float((ncr > 1).mean()),
                             share_T_differs_from_first=float((Tf != T).mean()), mean_crossings=float(ncr.mean()),
                             rho_Tfirst_flip=float(stats.spearmanr(Tf, FL)[0]), rho_Tfirst_err=float(stats.spearmanr(Tf, err)[0]))
    RES["incremental_err"] = lr_test_incremental(err, mg, T, NB)
    RES["incremental_flip"] = lr_test_incremental((FL > 0).astype(float), mg, T, NB)
    RES["E7_deferral"] = []
    for tau in [25, 50, 100]:
        d = T > tau
        thr = np.quantile(mg, d.mean()); dm = mg < thr
        RES["E7_deferral"].append(dict(tau=tau, deferred=float(d.mean()), auto_acc=float(1 - err[~d].mean()),
                                       deferred_acc=float(1 - err[d].mean()),
                                       flip_captured=float(FL[d].sum() / FL.sum()),
                                       margin_auto_acc=float(1 - err[~dm].mean()),
                                       margin_flip_captured=float(FL[dm].sum() / FL.sum()),
                                       neutral_deferred=float((Tn > tau).mean())))
    p_raw = 1 / (1 + np.exp(-F[:, -1]))
    cb = mg >= L
    RES["calibration_raw"] = dict(ece=ece(p_raw, y), brier=float(brier_score_loss(y, p_raw)),
                                  observed_acc_outside_band=float(1 - err[cb].mean()), share_outside_band=float(cb.mean()),
                                  observed_acc_inside_band=float(1 - err[~cb].mean()))

    # pipeline B baselines (calibrated confidence, conformal) on an 80/20 split of each training fold
    FB = np.zeros((len(y), NB)); pcal = np.zeros(len(y))
    conf_sets = {a: np.zeros((len(y), 2), bool) for a in (0.05, 0.10, 0.20)}
    GB = dict(n_estimators=NB, learning_rate=0.1, max_depth=3, random_state=0)
    for k, (tr, te) in enumerate(folds):
        tr_p, tr_c = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=k)
        vec = vec_fit(pol.loc[tr_p, "text"])
        mdl = GradientBoostingClassifier(**GB).fit(vec.transform(pol.loc[tr_p, "text"]), y[tr_p])
        FB[te] = staged(mdl, vec.transform(pol.loc[te, "text"]), NB)
        fc = mdl.decision_function(vec.transform(pol.loc[tr_c, "text"]))
        platt = LogisticRegression().fit(fc.reshape(-1, 1), y[tr_c])
        pc_cal = platt.predict_proba(fc.reshape(-1, 1))[:, 1]
        pcal[te] = platt.predict_proba(FB[te, -1].reshape(-1, 1))[:, 1]
        s_cal = 1 - np.where(y[tr_c] == 1, pc_cal, 1 - pc_cal); ncal = s_cal.size
        for a in conf_sets:
            q = np.quantile(s_cal, min(1, np.ceil((ncal + 1) * (1 - a)) / ncal), method="higher")
            conf_sets[a][te, 1] = (1 - pcal[te]) <= q
            conf_sets[a][te, 0] = pcal[te] <= q
    errB = ((FB[:, -1] > 0).astype(int) != y).astype(float)
    TB = decision_escape_time(FB, L); mB = np.abs(FB[:, -1]); confB = np.maximum(pcal, 1 - pcal)
    RES["baselines"] = dict(auc=float(roc_auc_score(y, FB[:, -1])), acc=float(1 - errB.mean()),
                            calibrated=dict(ece=ece(pcal, y), brier=float(brier_score_loss(y, pcal)),
                                            ece_raw=ece(1 / (1 + np.exp(-FB[:, -1])), y)),
                            aurc=boot_aurc_diff(errB, {"escape_time": (TB, mB), "margin": (-mB, None),
                                                       "calibrated_confidence": (-confB, None)}, B=500))
    RES["baselines"]["conformal"] = []
    for a, S in conf_sets.items():
        single = S.sum(1) == 1
        predc = np.where(S[:, 1] & ~S[:, 0], 1, 0)
        cover = np.where(y == 1, S[:, 1], S[:, 0]).mean()
        RES["baselines"]["conformal"].append(dict(alpha=a, coverage=float(cover), deferred=float(1 - single.mean()),
                                                  singleton_acc=float((predc[single] == y[single]).mean())))
    curves = {}
    for nm, (pr, se) in {"Escape time $T(x)$": (TB, mB), "Final margin $|F_N|$": (-mB, None),
                         "Calibrated confidence": (-confB, None)}.items():
        cov, risk = risk_coverage(errB, order_by(pr, se))
        curves[nm] = (cov, risk)
    RES["_curves"] = {k: dict(cov=v[0][::20].tolist(), risk=v[1][::20].tolist()) for k, v in curves.items()}
    RES["_conformal_points"] = [(1 - r["deferred"], 1 - r["singleton_acc"]) for r in RES["baselines"]["conformal"]]

    trajectory_figure(F, T, RES["E7"], NB, L, f"{OUT}/fig_tweets.png", "Negative-sentiment score $F_n(x)$",
                      "Share of neutral tweets", "$+L$: negative", "$-L$: positive")
    save_json(RES, f"{OUT}/results_C.json")
    return RES


# =============================================================================
# W - workflow diagram and risk-coverage figure (from saved results)
# =============================================================================
def part_W(OUT):
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=300)
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    cols = [("Conceptual lens", "#e8eef6",
             ["Schmitt: decision on", "the exception;", "friend-enemy as", "inclusion-exclusion", "(critical analogy)"]),
            ("Synthetic model", "#fdf0e2",
             ["Mandelbrot iteration", "Eq (1)-(13): escape", "time, distance bound,", "uncertainty exponent,", "three-zone rule"]),
            ("Empirical evaluation", "#eef3ea",
             ["Decision escape time", "T(x), Eq (15), on", "gradient boosting:", "students (n = 4,424)", "tweets (n = 25,000)"]),
            ("Comparison and", "#f2f2f2",
             ["sensitivity: margin,", "calibrated, conformal,", "ensemble deferral;", "L, learning rate,", "budgets, perturbations"]),
            ("Design and governance", "#f6e9e9",
             ["Deferral zones, budgets,", "boundary-mass indicators;", "rule-bound review", "(normative argument)", ""])]
    w, gap = 17.6, 2.5
    for k, (title, col, lines) in enumerate(cols):
        x0 = 1 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x0, 8), w, 44, boxstyle="round,pad=0.4,rounding_size=1.5", fc=col, ec=DARK, lw=0.8))
        ax.text(x0 + w / 2, 47, title, ha="center", va="center", fontsize=7.6, weight="bold", color=DARK)
        for j, ln in enumerate(lines):
            ax.text(x0 + w / 2, 39 - j * 5.6, ln, ha="center", va="center", fontsize=6.4, color="#222222")
        if k < len(cols) - 1:
            ax.annotate("", xy=(x0 + w + gap - 0.3, 30), xytext=(x0 + w + 0.6, 30),
                        arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.0))
    ax.text(50, 3, "Mathematical results (synthetic)  |  empirical observations (two datasets)  |  normative argument",
            ha="center", fontsize=6.8, color="#444444", style="italic")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_workflow.png"); plt.close(fig)

    B = json.load(open(f"{OUT}/results_B.json")); C = json.load(open(f"{OUT}/results_C.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), dpi=300, sharey=False)
    sty = {"Escape time $T(x)$": (ORANGE, "-"), "Final margin $|F_N|$": (DARK, "--"),
           "Calibrated confidence": (BLUE, ":"), "Ensemble disagreement": ("#6a994e", "-.")}
    for ax, R, title in [(axs[0], B, "(a) Students"), (axs[1], C, "(b) Tweets")]:
        for nm, cv in R["_curves"].items():
            c, ls = sty[nm]
            ax.plot(cv["cov"], 100 * np.array(cv["risk"]), color=c, ls=ls, lw=1.3, label=nm)
        pts = np.array(R["_conformal_points"])
        ax.scatter(pts[:, 0], 100 * pts[:, 1], color=RED, marker="x", s=25, zorder=5,
                   label="Split conformal ($\\alpha$ = 0.05, 0.10, 0.20)")
        ax.set_xlabel("Coverage (share decided automatically)"); ax.set_ylabel("Risk: error rate (%)")
        ax.set_title(title, fontsize=9, loc="left"); ax.set_xlim(0.2, 1.0)
    axs[0].legend(fontsize=6.3, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_risk_coverage.png"); plt.close(fig)


if __name__ == "__main__":
    part, OUT = sys.argv[1], sys.argv[2]
    if part == "A":
        part_A(OUT)
    elif part == "B":
        part_B(OUT, sys.argv[3])
    elif part == "C":
        part_C(OUT, sys.argv[3])
    elif part == "W":
        part_W(OUT)

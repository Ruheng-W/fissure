#!/usr/bin/env python
"""Publication comparison plates for FISSURE.

Usage:
    python make_figures.py --data <dir with the *.npz embeddings> [--out ../figures]

Every number drawn is read from final_scorecard.json and baselines_dev.json
(looked up next to this script, else in --data). Every scatter panel draws
every point of its dataset; nothing is subsampled.
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import os

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

NAVY, GOLD, GOLD_INK = "#2E3B8E", "#E6A020", "#A86A00"
GREY, LIGHT, INK, CRIMSON = "#8C8C8C", "#D9D9D9", "#222222", "#C0392B"
BAND = "#F3F4F6"
RARE = ["#C0392B", "#2A9D8F", "#7B5EA7", "#D9772B", "#5B8C3A"]
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7.4, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
    "axes.linewidth": 0.75, "axes.edgecolor": "#2A2A2A", "axes.grid": False,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.75,
    "ytick.major.width": 0.75, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})


# ---------------------------------------------------------------- helpers
def many_colors(n, seed=3):
    base = np.vstack([plt.get_cmap(c)(np.arange(20))[:, :3] for c in ("tab20", "tab20b", "tab20c")])
    rng = np.random.default_rng(seed)
    return base[rng.permutation(len(base))][np.arange(n) % len(base)]


def panel_title(ax, letter, title, dx=-2, up=27):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, up), textcoords="offset points",
                fontsize=11.5, fontweight="bold", color="#111111", ha="left", va="bottom", annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(dx + 13, up + 1), textcoords="offset points",
                fontsize=8.3, color=INK, ha="left", va="bottom", annotation_clip=False)


def embed_frame(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#9AA1AD"); s.set_linewidth(0.6)


def scatter_all(ax, xy, colors, s=1.0, alpha=0.8, seed=0):
    """Draw every point, in shuffled order so no group paints over another."""
    order = np.random.default_rng(seed).permutation(len(xy))
    c = colors[order] if isinstance(colors, np.ndarray) and colors.ndim == 2 else colors
    ax.scatter(xy[order, 0], xy[order, 1], c=c, s=s, alpha=alpha, linewidths=0, rasterized=True)
    ax.margins(0.03)
    embed_frame(ax)


def head(ax, name, color, sub, fs=6.6):
    kw = dict(xy=(0, 1), xycoords="axes fraction", textcoords="offset points", va="bottom", annotation_clip=False)
    ax.annotate(name, xytext=(0, 13), fontsize=7.4, fontweight="bold", color=color, **kw)
    ax.annotate(sub, xytext=(0, 3.5), fontsize=fs, color=INK, **kw)


def rnd(x, nd):
    """Round half up on the decimal value as written in the JSON (0.3705 -> 0.371)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pct(x, nd=0):
    """A fraction as a percentage, rounded half up on its exact decimal value."""
    return str((Decimal(repr(float(x))) * 100).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def f3(x):
    return rnd(x, 3)


# ---------------------------------------------------------------- plate 1
ADV_NAMES = {"traj": "trajectory", "line": "line", "ring": "ring", "cauchy": "Cauchy", "banana": "banana",
             "swiss": "Swiss roll", "sheet": "sheet", "paired": "small-N", "depth": "depth"}


def multiseed_note(adv):
    """Footnote for the extra structureless inputs, built from whatever keys the scorecard holds.

    Keys with several seeds ("190/192") are listed one by one; single-run inputs ("1/1") are
    counted together with the range of their sizes read from the key names.
    """
    import re
    multi, single, sizes = {}, [], []
    for key, val in adv.items():
        ok, tot = (int(v) for v in str(val).split("/"))
        if tot > 1:
            stem = key.split("_")[0]
            name = ADV_NAMES.get(stem, stem)
            o, t = multi.get(name, (0, 0))
            multi[name] = (o + ok, t + tot)
        else:
            single.append(ok)
            m = re.search(r"_(\d+)([kM])(?:_|$)", key)
            if m:
                sizes.append((int(m.group(1)) * (1000 if m.group(2) == "k" else 1000000), m.group(1) + m.group(2)))
    multi = [f"{n} {o}/{t}" for n, (o, t) in multi.items()]
    lines = []
    if multi:
        lines.append("Fresh seeds giving 1 cluster: " + multi[0] + ",")
        rest = multi[1:]
        while rest:  # at most four per line, so the note stays inside the plate's right edge
            lines.append(", ".join(rest[:4]) + ("," if len(rest) > 4 else ""))
            rest = rest[4:]
    if single:
        rng = f", {min(sizes)[1]}\u2013{max(sizes)[1]} points" if sizes else ""
        lines.append(f"{sum(single)} of {len(single)} tested skewed/heavy-tailed, {min(sizes)[1]}\u2013{max(sizes)[1]}: K = 1"
                     if sizes else f"{sum(single)} of {len(single)} tested skewed/heavy-tailed inputs: K = 1")
    return ("\n" + "\n".join(lines)) if lines else ""


NULLS = [("null_iso_gauss_10k", "Round Gaussian"), ("null_aniso_gauss_10k", "Stretched Gaussian"),
         ("null_student_t_10k", "Heavy-tailed"), ("null_swiss_roll_3d_15k", "Swiss roll"),
         ("null_smooth_traj_10k", "Smooth trajectory"), ("null_uniform_sheet_10k", "Uniform sheet")]


def plate1(D, SC, BL, out):
    fig = plt.figure(figsize=(7.8, 6.9))
    top, bot = 0.615, 0.06
    hT, hB = 0.26, 0.355
    w = 0.142
    xs = [0.035, 0.035 + w + 0.012, 0.365, 0.365 + w + 0.012]
    axA1, axA2, axB1, axB2 = [fig.add_axes([x, top, w, hT]) for x in xs]
    axC = fig.add_axes([0.795, top + 0.01, 0.162, hT - 0.04])
    lift = 0.04                                      # room under D and E for their notes
    axD = fig.add_axes([0.035, bot + lift, 0.29, hB - lift])
    axE = fig.add_axes([0.345, bot + lift, 0.29, hB - lift])
    axF1 = fig.add_axes([0.765, bot + 0.2, 0.225, 0.155])
    axF2 = fig.add_axes([0.775, bot + 0.005, 0.205, 0.108])

    # A: featureless Gaussian
    z = D["null_iso_gauss_10k"]
    kl = BL["null_iso_gauss_10k"]["methods"]["leiden_res_1.0"]["k_pred"]
    kf = SC["dev_fissure_gpu"]["null_iso_gauss_10k"]["k_pred"]
    scatter_all(axA1, z["emb"], many_colors(kl)[z["y_leiden"]], s=1.4, alpha=0.85)
    scatter_all(axA2, z["emb"], NAVY, s=1.4, alpha=0.55)
    head(axA1, "Leiden", GOLD_INK, f"{kl} clusters reported")
    head(axA2, "FISSURE", NAVY, f"{kf} cluster")
    axA1.set_xlabel(f"MERIDIAN, all {len(z['emb']):,} points", fontsize=6.6, color="#555555", loc="left")
    panel_title(axA1, "A", "One Gaussian blob, no structure", dx=-2)

    # B: Swiss roll
    z = D["null_swiss_roll_3d_15k"]
    xy = z["X"][:, [0, 2]]
    kl = BL["null_swiss_roll_3d_15k"]["methods"]["leiden_res_1.0"]["k_pred"]
    kf = SC["dev_fissure_gpu"]["null_swiss_roll_3d_15k"]["k_pred"]
    scatter_all(axB1, xy, many_colors(kl, 5)[z["y_leiden"]], s=1.2, alpha=0.85)
    scatter_all(axB2, xy, NAVY, s=1.2, alpha=0.55)
    for a in (axB1, axB2):
        a.set_aspect("equal", adjustable="datalim")
    head(axB1, "Leiden", GOLD_INK, f"{kl} clusters reported")
    head(axB2, "FISSURE", NAVY, f"{kf} cluster")
    axB1.set_xlabel(f"Side view, all {len(xy):,} points", fontsize=6.6, color="#555555", loc="left")
    panel_title(axB1, "B", "One continuous rolled sheet", dx=-2)

    # C: calibration matrix
    cols = [("FISSURE", None), ("Leiden", "leiden_res_1.0"), ("Louvain", "louvain"),
            ("PhenoGraph", "phenograph"), ("HDBSCAN", "hdbscan_15")]
    rows = NULLS + [("null_1M_32d", "Gaussian, 1M")]
    nr, nc = len(rows), len(cols)
    axC.set_xlim(0, nc); axC.set_ylim(nr, 0)
    for s in axC.spines.values():
        s.set_visible(False)
    axC.tick_params(length=0)
    axC.set_yticks(np.arange(nr) + 0.5, [r[1] for r in rows])
    axC.set_xticks(np.arange(nc) + 0.5, [c[0] for c in cols], rotation=38, ha="left", rotation_mode="anchor")
    axC.xaxis.tick_top()
    axC.get_xticklabels()[0].set_color(NAVY); axC.get_xticklabels()[0].set_fontweight("bold")
    for i, (key, _) in enumerate(rows):
        for j, (_, m) in enumerate(cols):
            if m is None:
                r = SC["megascale_gpu"][key] if key == "null_1M_32d" else SC["dev_fissure_gpu"][key]
            else:
                r = BL.get(key, {}).get("methods", {}).get(m)
            if r is None:
                fc, txt, tc = "#FAFAFA", "\u2013", "#AAAAAA"
            elif r["k_pred"] == 1 and r.get("noise_frac", 0) == 0:
                fc, txt, tc = NAVY, "1", "white"
            elif r.get("noise_frac", 0) >= 0.5:
                fc, txt, tc = "#E4E4E4", f"{pct(r['noise_frac'])}%", "#444444"
            else:
                t = min(1.0, np.log10(r["k_pred"]) / np.log10(60))
                fc = tuple(np.array([1.0, 0.95, 0.86]) * (1 - t) + np.array([0.90, 0.63, 0.13]) * t)
                txt, tc = str(r["k_pred"]), "#3A2500"
            axC.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=fc, ec="none"))
            axC.text(j + 0.5, i + 0.52, txt, ha="center", va="center", fontsize=5.6 if txt.endswith("%") else 6.6, color=tc)
    adv = SC.get("adversarial_multiseed", {})
    ms_note = multiseed_note(adv)
    axC.text(-3.2, nr + 0.25,
             "Number: clusters reported (truth is 1)\nGrey %: points left unassigned\n\u2013 : not run at this size" + ms_note,
             fontsize=6.0, color="#444444", va="top", linespacing=1.42)
    axC.annotate("C", xy=(0, 1), xycoords="axes fraction", xytext=(-78, 44), textcoords="offset points",
                 fontsize=11.5, fontweight="bold", color="#111111", annotation_clip=False)
    axC.annotate("Seven structureless inputs", xy=(0, 1), xycoords="axes fraction", xytext=(-65, 45),
                 textcoords="offset points", fontsize=8.3, color=INK, annotation_clip=False)

    # D, E: one giant population plus five rare ones
    z = D["rare_extreme_50k"]
    emb, yt = z["emb"], z["y_true"]
    n = len(emb)
    L = BL["rare_extreme_50k"]["methods"]["leiden_res_1.0"]
    F = SC["dev_fissure_gpu"]["rare_extreme_50k"]
    giant = np.bincount(yt).argmax()
    rare_ids = [k for k in np.argsort(np.bincount(yt)) if k != giant]
    scatter_all(axD, emb, many_colors(L["k_pred"], 11)[z["y_leiden"]], s=0.8, alpha=0.75)
    head(axD, "Leiden", GOLD_INK, f"{L['k_pred']} clusters reported")
    axD.set_xlabel(f"MERIDIAN, all {n:,} points\nlargest piece: {pct(L['giant_dom_frac'])}% of the big population\n"
                   f"rare-group F1 {f3(L['rare_f1'])}, ARI {f3(L['ari'])}", fontsize=6.6, color="#555555", loc="left",
                   linespacing=1.4)
    panel_title(axD, "D", "A single big population is cut apart", dx=-2)

    yf = z["y_fissure"]
    gf = np.bincount(yf).argmax()                    # the cluster holding the big population
    m = yf == gf
    order = np.random.default_rng(0).permutation(np.flatnonzero(m & (yt == giant)))
    axE.scatter(emb[order, 0], emb[order, 1], c=LIGHT, s=0.8, alpha=0.7, linewidths=0, rasterized=True)
    used = {}
    for k in np.unique(yf):                          # clusters other than the big one: a rare group separated
        if k == gf:
            continue
        mk = yf == k
        tk = np.bincount(yt[mk], minlength=yt.max() + 1).argmax()
        col = RARE[rare_ids.index(tk) % len(RARE)] if tk in rare_ids else GREY
        axE.scatter(emb[mk, 0], emb[mk, 1], c=col, s=7, alpha=0.95, linewidths=0.25, edgecolors="white",
                    rasterized=True, zorder=3)
        if tk in rare_ids:
            used[tk] = (np.median(emb[mk], axis=0), col)   # median: sits on the group, not between strays
    missed = [tk for tk in rare_ids if tk not in used]
    for tk in missed:                                # rare groups left inside the big cluster: open grey rings
        mk = (yt == tk) & m
        axE.scatter(emb[mk, 0], emb[mk, 1], s=8, facecolors="none", edgecolors="#6B6B6B", linewidths=0.45,
                    rasterized=True, zorder=3)
        used[tk] = (np.median(emb[yt == tk], axis=0), "#555555")
    embed_frame(axE)
    axE.set_xlim(axD.get_xlim()); axE.set_ylim(axD.get_ylim())
    fig.canvas.draw()
    tr = axE.transData.transform
    cents = {tk: tr(c) for tk, (c, _) in used.items()}
    rare_px = tr(emb[yt != giant])
    cands = [((9, 0), "left", "center"), ((-9, 0), "right", "center"), ((0, 8), "center", "bottom"), ((0, -8), "center", "top")]
    cands += [((24 * cx, 24 * cy), "left" if cx > 0 else "right" if cx < 0 else "center",
               "bottom" if cy > 0 else "top" if cy < 0 else "center")
              for cx, cy in ((1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1.3), (0, -1.3), (1.5, 0), (-1.5, 0))]   # these get a leader
    giant_px = tr(emb[yt == giant])
    (ax0, ay0), (ax1, ay1) = tr((axE.get_xlim()[0], axE.get_ylim()[0])), tr((axE.get_xlim()[1], axE.get_ylim()[1]))
    px = fig.dpi / 72.0
    placed = []
    for tk, (c, col) in used.items():
        txt = f"{pct((yt == tk).sum() / n, 2)}%"
        wpx, hpx = 0.62 * 6.6 * len(txt) * px, 8 * px
        best, bscore, bbox = cands[0], -np.inf, None
        for (dx, dy), ha, va in cands:               # label where it is farthest from every other rare point
            x0 = cents[tk][0] + dx * px - (wpx if ha == "right" else wpx / 2 if ha == "center" else 0)
            y0 = cents[tk][1] + dy * px - (hpx if va == "top" else hpx / 2 if va == "center" else 0)
            if x0 < ax0 + 4 or x0 + wpx > ax1 - 4 or y0 < ay0 + 4 or y0 + hpx > ay1 - 4:
                continue
            ddx = np.maximum(0, np.maximum(x0 - rare_px[:, 0], rare_px[:, 0] - x0 - wpx))
            ddy = np.maximum(0, np.maximum(y0 - rare_px[:, 1], rare_px[:, 1] - y0 - hpx))
            dist = np.hypot(ddx, ddy)
            mine = np.hypot(*(rare_px - cents[tk]).T) < 12 * px
            score = dist[~mine].min() if (~mine).any() else 0
            score = min(score, 14 * px) - (3 * px if max(abs(dx), abs(dy)) > 9 else 0)   # near spot wins when clear
            covered = ((giant_px[:, 0] > x0) & (giant_px[:, 0] < x0 + wpx) & (giant_px[:, 1] > y0) & (giant_px[:, 1] < y0 + hpx)).sum()
            score -= 1e4 * (covered > 3)                 # never set a label on top of the big population
            for bx, by, bw, bh in placed:            # and clear of labels already placed
                gap = np.hypot(max(0, bx - x0 - wpx, x0 - bx - bw), max(0, by - y0 - hpx, y0 - by - bh))
                score = min(score, gap)
            if score > bscore:
                best, bscore, bbox = ((dx, dy), ha, va), score, (x0, y0, wpx, hpx)
        (dx, dy), ha, va = best
        if bbox is not None:
            placed.append(bbox)
        axE.annotate(txt, xy=c, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=6.6, color=col,
                     fontweight="normal" if tk in missed else "bold", path_effects=HALO, zorder=5,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.5, shrinkA=1, shrinkB=3) if max(abs(dx), abs(dy)) > 9 else None)
    nfound = len(rare_ids) - len(missed)
    head(axE, "FISSURE", NAVY, f"{F['k_pred']} cluster{'s' if F['k_pred'] != 1 else ''} reported")
    key = []
    if nfound:
        key.append("colour: rare groups separated")
    if missed:
        key.append("rings: rare groups not separated")
    axE.set_xlabel(f"grey: big population ({pct((yt == giant).sum() / n, 1)}% of points)\n"
                   + "; ".join(key) + " (share of points)\n"
                   + f"{pct(F['giant_dom'])}% in one piece; rare-group F1 {f3(F['rare_f1'])}, ARI {f3(F['ari'])}", fontsize=6.6, color="#555555", loc="left",
                   linespacing=1.4)
    if not missed:
        ttl = f"Kept whole, all {len(rare_ids)} rare groups found"
    elif nfound == 0:
        ttl = "Kept whole, rare groups merged in"
    else:
        ttl = f"Kept whole, {nfound} of {len(rare_ids)} rare groups separated"
    if F["giant_splits"] != 1:
        ttl = f"{nfound} of {len(rare_ids)} rare groups separated"
    panel_title(axE, "E", ttl, dx=-2)

    # F1: hierarchy
    H = SC["hierarchy_consistency"]
    hrows = [("multiscale_imbalanced_40k", "Unequal sizes\n40k points"), ("hierarchical_tree_30k", "Nested tree\n30k points")]
    levels = [("super", "Coarse"), ("mid", "Middle"), ("leaf", "Fine")]
    axF1.set_xlim(0, 3); axF1.set_ylim(2, 0)
    for s in axF1.spines.values():
        s.set_visible(False)
    axF1.tick_params(length=0)
    axF1.set_xticks(np.arange(3) + 0.5, [l[1] for l in levels]); axF1.xaxis.tick_top()
    axF1.set_yticks(np.arange(2) + 0.5, [r[1] for r in hrows])
    for i, (key, _) in enumerate(hrows):
        for j, (lv, _) in enumerate(levels):
            axF1.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc="#E9EBF6", ec="none"))
            axF1.text(j + 0.5, i + 0.36, f"{H[key][lv + '_K']} groups", ha="center", va="center", fontsize=6.6, color=INK)
            axF1.text(j + 0.5, i + 0.68, f"ARI {f3(H[key][lv + '_ari'])}", ha="center", va="center",
                      fontsize=6.6, color=NAVY, fontweight="bold")
    axF1.annotate("F", xy=(0, 1), xycoords="axes fraction", xytext=(-58, 29), textcoords="offset points",
                  fontsize=11.5, fontweight="bold", color="#111111", annotation_clip=False)
    exact = all(float(f3(H[k][lv + "_ari"])) == 1.0 for k, _ in hrows for lv, _ in levels)
    axF1.annotate("Three nested levels, all exact" if exact else "Three nested levels from one run", xy=(0, 1), xycoords="axes fraction", xytext=(-45, 30),
                  textcoords="offset points", fontsize=8.3, color=INK, annotation_clip=False)

    # F2: scaling
    M = SC["megascale_gpu"]
    a, b = M["atlas_1M_20cls_rare"], M["atlas_10M_20cls_rare"]
    axF2.plot([a["N"], b["N"]], [a["time_s"], b["time_s"]], "-o", color=NAVY, lw=1.6, ms=4.5)
    axF2.plot([a["N"], b["N"]], [a["time_s"], a["time_s"] * b["N"] / a["N"]], "--", color=GREY, lw=0.8)
    axF2.text(1.25e7, a["time_s"] * b["N"] / a["N"], "linear", fontsize=6.3, color=GREY, ha="left", va="center")
    axF2.set_xscale("log"); axF2.set_yscale("log")
    lin = a["time_s"] * b["N"] / a["N"]
    y_lo = 10.0 ** np.floor(np.log10(min(a["time_s"], b["time_s"]) / 2.5))
    axF2.set_xlim(5e5, 2.4e7); axF2.set_ylim(y_lo, lin * 1.6)
    axF2.set_xticks([1e6, 1e7], ["1M", "10M"]); dec = [10.0 ** e for e in range(int(np.ceil(np.log10(y_lo))), int(np.floor(np.log10(lin * 1.6))) + 1)]
    axF2.set_yticks(dec, [f"{d:g}" for d in dec])
    axF2.minorticks_off()
    axF2.set_xlabel("Points (20 groups, rarest 0.05%)"); axF2.set_ylabel("GPU seconds\n(log scale)")
    axF2.annotate(f"{rnd(a['time_s'], 1)} s\n{rnd(a['peak_vram_gb'], 1)} GB", xy=(a["N"], a["time_s"]), xytext=(0, 6),
                  textcoords="offset points", fontsize=6.5, color=NAVY, va="bottom", ha="center")
    axF2.annotate(f"{rnd(b['time_s'], 1)} s\n{rnd(b['peak_vram_gb'], 1)} GB", xy=(b["N"], b["time_s"]), xytext=(9, -8),
                  textcoords="offset points", fontsize=6.5, color=NAVY, va="top", ha="center")
    def ari_txt(x):
        """Three decimals, or four when three would hide a shortfall from 1 (0.9994 stays 0.9994)."""
        return f3(x) if float(x) == 1.0 or float(x) < 0.999 else rnd(x, 4)
    lines = []
    if a["k_pred"] < a["true_K"] and b["k_pred"] < b["true_K"]:
        lines.append(f"1M & 10M: {a['k_pred']} of {a['true_K']} groups")
        lines.append(f"ARI {ari_txt(a['ari'])} (1M) / {ari_txt(b['ari'])} (10M)")
        lines.append("(rarest 0.05% group merged under 65k Voronoi)")
    else:
        both_exact = all(r["k_pred"] == r["true_K"] and float(r["ari"]) == 1.0 and float(r["rare_0.05pct_f1"]) == 1.0
                         for r in (a, b))
        if both_exact:
            sr = f" ({a['rare_0.05pct_8seeds']} seeds at 1M)" if "rare_0.05pct_8seeds" in a else ""
            lines.append(f"1M and 10M: {a['k_pred']} of {a['true_K']} groups, ARI {ari_txt(a['ari'])},")
            lines.append(f"rare F1 {f3(a['rare_0.05pct_f1'])}{sr}")
        for lab, r in (() if both_exact else (("1M", a), ("10M", b))):
            rf = r["rare_0.05pct_f1"]
            if r["k_pred"] == r["true_K"]:
                sr = f" ({r['rare_0.05pct_8seeds']} seeds)" if "rare_0.05pct_8seeds" in r else ""
                lines.append(f"{lab}: {r['k_pred']} of {r['true_K']}{sr}, ARI {ari_txt(r['ari'])}, rare F1 {f3(rf)}")
            else:
                lines.append(f"{lab}: {r['k_pred']} of {r['true_K']} groups, ARI {ari_txt(r['ari'])}")
                lines.append(f"(the rarest 0.05% group is merged, F1 {f3(rf)})" if rf < 0.5 else f"(rarest F1 {f3(rf)})")
    axF2.text(-0.42, 1.08, "\n".join(lines), transform=axF2.transAxes, fontsize=6.5, color=INK, va="bottom",
              linespacing=1.35)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig1_null_and_resolution_limit.{ext}"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- plate 2
REAL = [("mnist_70k", "Handwritten digits, 70k", False), ("fmnist_70k", "Clothing images, 70k", False),
        ("immune_33k", "Immune cells, 33k", False), ("heart_60k", "Heart cells, 60k", False),
        ("hydra_22k", "Hydra cells, 22k", False), ("human_pancreas", "Pancreas, 16k", True),
        ("human_lung", "Lung, 32k", True), ("pbmc3k", "Blood cells, 2.6k", True),
        ("paul15", "Blood progenitors, 2.7k", True)]
LEIDEN_RES = ["leiden_res_0.2", "leiden_res_0.5", "leiden_res_1.0", "leiden_res_2.0", "leiden_res_5.0"]


def methods_for(SC, BL, key):
    """All method results for one dataset, FISSURE first."""
    if key in SC["blind_holdout"]:
        m = dict(SC["blind_holdout"][key]["methods"])
        return m, SC["blind_holdout"][key]["N"]
    m = dict(BL[key]["methods"])
    m["fissure_gpu"] = SC["dev_fissure_gpu"][key]
    m["fissure_cpu"] = SC["dev_fissure_cpu"][key]
    return m, BL[key]["N"]


def match_colors(y_pred, y_true, pal):
    """Colour each predicted cluster by the true class it mostly holds; split classes get shades."""
    out = np.zeros((len(y_pred), 3))
    seen = {}
    for k in np.unique(y_pred):
        mk = y_pred == k
        t = np.bincount(y_true[mk]).argmax()
        j = seen.get(t, 0); seen[t] = j + 1
        c = np.array(pal[t % len(pal)])
        out[mk] = c if j == 0 else (c * (0.55 if j % 2 else 1.0) + (0 if j % 2 else 0.45) * (1 - c))
    return out


def plate2(D, SC, BL, out):
    fig = plt.figure(figsize=(7.8, 7.0))
    top, hT = 0.655, 0.262
    w = hT * 7.0 / 7.8
    axA = fig.add_axes([0.03, top, w, hT]); axB = fig.add_axes([0.03 + w + 0.018, top, w, hT])
    wc = (0.99 - (0.03 + 2 * w + 0.018 + 0.04) - 0.012) / 2
    xc = 0.03 + 2 * w + 0.018 + 0.04
    axC1 = fig.add_axes([xc, top, wc, hT]); axC2 = fig.add_axes([xc + wc + 0.012, top, wc, hT])
    axD1 = fig.add_axes([0.205, 0.105, 0.195, 0.44]); axD2 = fig.add_axes([0.415, 0.105, 0.195, 0.44])
    axE = fig.add_axes([0.71, 0.255, 0.28, 0.29])

    pal10 = [mpl.colors.to_rgb(c) for c in ("#2E3B8E", "#E6A020", "#2A9D8F", "#C0392B", "#7B5EA7",
                                              "#5B8C3A", "#D9772B", "#56B4E9", "#B5567D", "#555555")]
    # A, B: digits
    z = D["mnist_70k"]
    mm, _ = methods_for(SC, BL, "mnist_70k")
    F, L = mm["fissure_gpu"], mm["leiden_res_1.0"]
    scatter_all(axA, z["emb"], match_colors(z["y_fissure"], z["y_true"], pal10), s=0.6, alpha=0.7)
    scatter_all(axB, z["emb"], match_colors(z["y_leiden"], z["y_true"], pal10), s=0.6, alpha=0.7)
    n_true = len(np.unique(z["y_true"]))
    def merged_split(y):
        maj = [np.bincount(z["y_true"][y == k]).argmax() for k in np.unique(y)]
        return n_true - len(set(maj)), len(maj) - len(set(maj))
    (fm, fs), (lm, ls_) = merged_split(z["y_fissure"]), merged_split(z["y_leiden"])
    def note(m, sp):
        parts = ([f"{m} digit{'s' if m > 1 else ''} merged"] if m else []) + \
                ([f"{sp} extra piece{'s' if sp > 1 else ''} (shades)"] if sp else [])
        return "; ".join(parts) if parts else "one cluster per digit"
    head(axA, "FISSURE", NAVY, f"{F['k_pred']} clusters  ARI {f3(F['ari'])}  NMI {f3(F['nmi'])}  {rnd(F['time_s'], 2)} s", fs=6.3)
    head(axB, "Leiden", GOLD_INK, f"{L['k_pred']} clusters  ARI {f3(L['ari'])}  NMI {f3(L['nmi'])}  {rnd(L['time_s'], 2)} s", fs=6.3)
    axA.set_xlabel(f"MERIDIAN, all {len(z['emb']):,} images\n{note(fm, fs)}", fontsize=6.6, color="#555555",
                   loc="left", linespacing=1.4)
    axB.set_xlabel(f"MERIDIAN, coloured by majority digit\n{note(lm, ls_)}", fontsize=6.6, color="#555555",
                   loc="left", linespacing=1.4)
    panel_title(axA, "A", "Digits, no settings")
    panel_title(axB, "B", "Digits, Leiden default (1.0)")

    # C: pancreas
    z = D["human_pancreas"]
    mm, _ = methods_for(SC, BL, "human_pancreas")
    F, L = mm["fissure_gpu"], mm["leiden_res_1.0"]
    pal = [mpl.colors.to_rgb(c) for c in ("#2E3B8E", "#E6A020", "#2A9D8F", "#C0392B", "#7B5EA7", "#5B8C3A",
                                           "#D9772B", "#56B4E9", "#B5567D", "#555555", "#0072B2", "#999933",
                                           "#882255", "#44AA99")]
    scatter_all(axC1, z["emb"], match_colors(z["y_fissure"], z["y_true"], pal), s=1.1, alpha=0.75)
    scatter_all(axC2, z["emb"], match_colors(z["y_leiden"], z["y_true"], pal), s=1.1, alpha=0.75)
    head(axC1, "FISSURE", NAVY, f"{F['k_pred']} clusters   ARI {f3(F['ari'])}   {rnd(F['time_s'], 2)} s")
    head(axC2, "Leiden", GOLD_INK, f"{L['k_pred']} clusters   ARI {f3(L['ari'])}   {rnd(L['time_s'], 2)} s")
    axC1.set_xlabel(f"MERIDIAN, all {len(z['emb']):,} cells; {len(np.unique(z['y_true']))} annotated types",
                    fontsize=6.6, color="#555555", loc="left")
    panel_title(axC1, "C", "Human pancreas")

    # D: scorecard
    ny = len(REAL)
    first_blind = [i for i, r in enumerate(REAL) if r[2]][0]
    for ax, met, lab in ((axD1, "ari", "Agreement with labels (ARI)"), (axD2, "nmi", "Shared information (NMI)")):
        ax.axhspan(first_blind - 0.5, ny - 0.5, color=BAND, zorder=0, lw=0)
        for i, (key, _, _) in enumerate(REAL):
            mm, _ = methods_for(SC, BL, key)
            rr = [mm[r][met] for r in LEIDEN_RES if r in mm]
            ax.plot([min(rr), max(rr)], [i, i], color=GOLD, lw=2.6, alpha=0.35, solid_capstyle="round", zorder=1)
            if "louvain" in mm:
                ax.plot(mm["louvain"][met], i, "o", ms=3.6, mfc=GREY, mec="white", mew=0.4, zorder=2)
            if "phenograph" in mm:
                ax.plot(mm["phenograph"][met], i, "s", ms=3.4, mfc=GREY, mec="white", mew=0.4, zorder=2)
            if "hdbscan_15" in mm:
                ax.plot(mm["hdbscan_15"][met], i, "D", ms=3.2, mfc="white", mec=GREY, mew=0.8, zorder=2)
            ax.plot(mm["leiden_res_1.0"][met], i, "o", ms=5.0, mfc=GOLD, mec="white", mew=0.5, zorder=3)
            ax.plot(mm["fissure_gpu"][met], i, "o", ms=6.0, mfc=NAVY, mec="white", mew=0.6, zorder=4)
        ax.set_ylim(ny - 0.5, -0.5); ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_xlabel(lab)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axD1.set_yticks(range(ny), [r[1] for r in REAL]); axD2.set_yticks([])
    axD2.text(1.0, first_blind - 0.33, "held out in v0.1.0", fontsize=6.3, color="#666666", ha="right", va="center")
    hd = sorted(methods_for(SC, BL, r[0])[0]["hdbscan_15"]["noise_frac"] for r in REAL
                if "hdbscan_15" in methods_for(SC, BL, r[0])[0])
    hs = [Line2D([], [], marker="o", ls="", ms=6, mfc=NAVY, mec="white", label="FISSURE (no settings)"),
          Line2D([], [], marker="o", ls="", ms=5, mfc=GOLD, mec="white", label="Leiden, default resolution 1.0"),
          Line2D([], [], color=GOLD, lw=2.6, alpha=0.35, label="Leiden, resolutions 0.2 to 5"),
          Line2D([], [], marker="o", ls="", ms=3.6, mfc=GREY, mec="white", label="Louvain"),
          Line2D([], [], marker="s", ls="", ms=3.4, mfc=GREY, mec="white", label="PhenoGraph"),
          Line2D([], [], marker="D", ls="", ms=3.2, mfc="white", mec=GREY, mew=0.8, label=f"HDBSCAN ({pct(hd[0])}\u2013{pct(hd[-1])}% unassigned)")]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.03, 0.005), ncol=3, fontsize=6.5,
               handletextpad=0.5, columnspacing=1.4, labelspacing=0.5)
    axD1.annotate("D", xy=(0, 1), xycoords="axes fraction", xytext=(-108, 7), textcoords="offset points",
                  fontsize=11.5, fontweight="bold", color="#111111", annotation_clip=False)
    axD1.annotate("Nine labelled datasets, no tuning", xy=(0, 1), xycoords="axes fraction", xytext=(-95, 8),
                  textcoords="offset points", fontsize=8.3, color=INK, annotation_clip=False)

    # E: wall clock. Real labelled datasets are joined by lines; the two synthetic
    # megascale runs are a separate segment so the two kinds of input are not read as one curve.
    series = {"fissure_gpu": [], "fissure_cpu": [], "leiden_res_1.0": [], "phenograph": [], "hdbscan_15": []}
    for key, _, _ in REAL:
        mm, n = methods_for(SC, BL, key)
        for s in series:
            if s in mm:
                series[s].append((n, mm[s]["time_s"]))
    style = {"fissure_gpu": (NAVY, "-", "o", 1.8, "FISSURE, GPU"), "fissure_cpu": (NAVY, "--", "o", 1.2, "FISSURE, CPU"),
             "leiden_res_1.0": (GOLD, "-", "o", 1.4, "Leiden, default"), "phenograph": (GREY, "-", "s", 1.0, "PhenoGraph"),
             "hdbscan_15": (GREY, ":", "D", 1.0, "HDBSCAN")}
    handles = []
    for s in ("hdbscan_15", "phenograph", "leiden_res_1.0", "fissure_cpu", "fissure_gpu"):
        pts = sorted(series[s]); c, ls, mk, lw, name = style[s]
        x, y = np.array(pts).T
        kw = dict(ls=ls, marker=mk, color=c, lw=lw, ms=3.0 if s != "fissure_gpu" else 3.8,
                  mfc="white" if s in ("fissure_cpu", "hdbscan_15") else c, mec=c, mew=0.8)
        axE.plot(x, y, zorder=4 if s.startswith("fissure") else 2, **kw)
        handles.append(Line2D([], [], label=name, **kw))
    M = SC["megascale_gpu"]
    mega = [(M[k]["N"], M[k]["time_s"]) for k in ("atlas_1M_20cls_rare", "atlas_10M_20cls_rare")]
    mx, my = np.array(mega).T
    axE.plot(mx, my, "-o", color=NAVY, lw=1.8, ms=3.8, mfc=NAVY, mec=NAVY, zorder=4)
    for (n, t), lab, (dx, dy), ha in zip(mega, ("1M", "10M"), ((-6, 0), (-5, 3)), ("right", "right")):
        axE.annotate(f"{rnd(t, 1)} s", xy=(n, t), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                     color=NAVY, fontweight="bold", ha=ha, va="center" if dy == 0 else "bottom")
    axE.text(mx[0] * 1.2, my[0] * 0.78, "FISSURE, GPU\nsynthetic, 20 groups",
             fontsize=6.3, color=NAVY, ha="center", va="top", linespacing=1.25)
    axE.set_xscale("log"); axE.set_yscale("log")
    axE.set_xlim(1.7e3, 2.2e7); axE.set_ylim(0.05, max(120, my.max() * 1.9))
    axE.set_xticks([1e4, 1e5, 1e6, 1e7], ["10k", "100k", "1M", "10M"])
    axE.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"]); axE.minorticks_off()
    axE.set_xlabel("Points clustered (log scale)"); axE.set_ylabel("Seconds (log scale)")
    leg = axE.legend(handles=handles[::-1], loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=6.3,
                     handlelength=2.6, labelspacing=0.35, borderaxespad=0.2,
                     title="Nine labelled datasets", title_fontsize=6.3)
    leg._legend_box.align = "left"
    leg.get_title().set_color("#666666")
    panel_title(axE, "E", "Seconds from 2.6k to 10M points", dx=-30, up=7)

    # E, lower: online assignment of new points
    O = SC["online_predict_and_ood"]
    rate = sorted(v["predict_cells_per_s"] for v in O.values())
    auc = sorted(v["ood_novelty_auroc"] for v in O.values())
    agree = sorted(v["self_predict_agreement"] for v in O.values())
    unchanged = not any(v["ref_mutated"] for v in O.values())
    y0 = 0.158
    fig.text(0.655, y0, "Adding new points to a finished clustering", fontsize=7.4, fontweight="bold", color=INK)
    def span(lo, hi, unit=""):
        return f"{lo}{unit}" if lo == hi else f"{lo}{unit}\u2013{hi}{unit}"
    if agree[0] == agree[-1] == 1.0:
        agree_txt = "100%"
    else:
        agree_txt = span(*(pct(v, 0 if v == 1.0 else 2) for v in (agree[0], agree[-1]))) + "%"
    facts = [(span(rnd(rate[0] / 1e3, 0), rnd(rate[-1] / 1e3, 0), "k"), "points assigned\nper second"),
             (agree_txt, "fitted points given\ntheir own label again"),
             (span(rnd(auc[0], 2), rnd(auc[-1], 2)), "AUROC flagging\nunseen classes")]
    for i, (big, small) in enumerate(facts):
        x = 0.655 + [0, 0.105, 0.236][i]
        fig.text(x, y0 - 0.043, big, fontsize=8.0, color=NAVY, fontweight="bold")
        fig.text(x, y0 - 0.053, small, fontsize=6.3, color="#444444", va="top", linespacing=1.25)
    fig.text(0.655, 0.052, "Hydra cells, digits" +
             ("; fitted clustering unchanged" if unchanged else ""), fontsize=6.3,
             color="#666666", va="top")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig2_benchmarks_and_blind_eval.{ext}"), dpi=300)
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory holding the *.npz embeddings and labels")
    ap.add_argument("--out", default=os.path.join(here, "..", "figures"))
    a = ap.parse_args()

    def load_json(name):
        for d in (here, a.data):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return json.load(open(p))
        raise FileNotFoundError(name)

    SC, BL = load_json("final_scorecard.json"), load_json("baselines_dev.json")
    D = {k: np.load(os.path.join(a.data, k + ".npz")) for k in
         ("null_iso_gauss_10k", "null_swiss_roll_3d_15k", "rare_extreme_50k", "mnist_70k", "human_pancreas")}
    os.makedirs(a.out, exist_ok=True)
    plate1(D, SC, BL, a.out)
    plate2(D, SC, BL, a.out)


if __name__ == "__main__":
    main()

"""Evaluation metrics."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.morphology import skeletonize

from tangentnet.eval.vessel_analysis import merge_junctions, topology_fov
from tangentnet.targets.graph import build_graph
from tangentnet.targets.v2 import angle_diff, dominant_angle

TOPO_ERODE = 10
WIN, STRIDE = 64, 32
EXT_TOL = 3.0
JUNC_MATCH = 6.0
SKEL_TOL = 2.0


def dilate_px(mask, r):
    m = mask > 0
    if not m.any():
        return np.zeros_like(m)
    return ndi.distance_transform_edt(~m) <= r


def dist_to(mask):
    m = mask > 0
    if not m.any():
        return np.full(m.shape, np.inf)
    return ndi.distance_transform_edt(~m)


def betti(win):
    """(b0, b1) of a binary window."""
    w = win.astype(np.uint8)
    b0 = cv2.connectedComponents(w, connectivity=8)[0] - 1
    n, lab = cv2.connectedComponents((1 - w).astype(np.uint8), connectivity=4)
    if n <= 1:
        return b0, 0
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    holes = set(range(1, n)) - set(border.tolist())
    return b0, len(holes)


def windows(region, win=WIN, stride=STRIDE):
    H, W = region.shape
    out = []
    for y in range(0, max(H - win, 0) + 1, stride):
        for x in range(0, max(W - win, 0) + 1, stride):
            if region[y : y + win, x : x + win].mean() >= 0.5:
                out.append((y, x))
    return out


def window_betti(mask, region, wins, win=WIN):
    m = (mask > 0) & region
    return np.array([betti(m[y : y + win, x : x + win]) for y, x in wins], int).reshape(-1, 2)


def gt_junctions_from_targets(junctions):
    out = []
    for j in merge_junctions(junctions):
        out.append(dict(centroid=[float(v) for v in j["centroid"]], kind=j["kind"], angle=None))
    raw = [j for j in junctions if len(j.get("axes", [])) >= 2]
    for j in out:
        if j["kind"] != "crossing" or not raw:
            continue
        c = np.array(j["centroid"])
        k = int(np.argmin([np.hypot(*(np.asarray(r["centroid"]) - c)) for r in raw]))
        ax = raw[k]["axes"]
        j["angle"] = float(
            np.degrees(max(angle_diff(ax[a], ax[b]) for a in range(len(ax)) for b in range(a + 1, len(ax))))
        )
    return out


def build_gt_cache(rec, junctions=None):
    fov = rec["fov"] > 0
    region = topology_fov(fov, TOPO_ERODE)
    gt = (rec["gt"] > 0) & fov
    skel = skeletonize(gt) & region
    wins = windows(region)
    c = dict(
        fov=fov,
        region=region,
        gt=gt,
        gt_skel=skel,
        gt_dil=dilate_px(gt, EXT_TOL),
        wins=np.array(wins, int).reshape(-1, 2),
        gt_betti=window_betti(gt, region, wins),
    )
    if rec.get("gt2") is not None:
        c["gt2_dil"] = dilate_px((rec["gt2"] > 0) & fov, EXT_TOL)
    ends = rec.get("ends_exact", rec.get("endpoints"))
    c["ends"] = np.zeros((0, 2), int) if ends is None else np.asarray(ends, int).reshape(-1, 2)
    if junctions is None and rec.get("junctions_gt") is not None:
        junctions = rec["junctions_gt"]
    if junctions is None:
        junctions = gt_junctions_from_targets(rec.get("junctions", []))
    c["junctions"] = [
        j for j in junctions if region[int(round(j["centroid"][0])), int(round(j["centroid"][1]))]
    ]
    for k in ("angles", "radius", "junction_disc"):
        if k in rec:
            c[k] = rec[k]
    les = [rec[k] > 0 for k in ("les_MA", "les_HE") if rec.get(k) is not None]
    if les:
        c["lesion"] = np.logical_or.reduce(les)
    return c


def conventional(pred, prob, gt, fov):
    P, G = pred[fov], gt[fov]
    tp, fp = float((P & G).sum()), float((P & ~G).sum())
    fn, tn = float((~P & G).sum()), float((~P & ~G).sum())
    mcc_d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = dict(
        F1=2 * tp / max(2 * tp + fp + fn, 1),
        SE=tp / max(tp + fn, 1),
        SP=tn / max(tn + fp, 1),
        ACC=(tp + tn) / max(P.size, 1),
        MCC=(tp * tn - fp * fn) / mcc_d if mcc_d > 0 else 0.0,
        IoU=tp / max(tp + fp + fn, 1),
    )
    if prob is not None:
        out["AUC"], out["AUPRC"] = auc_scores(prob[fov], G)
    return out


def auc_scores(score, label):
    """Exact ROC AUC (Mann-Whitney with ties) and average precision."""
    s = np.asarray(score, np.float64).ravel()
    y = np.asarray(label, bool).ravel()
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan"), float("nan")
    ranks = _rankdata(s)
    auc = (ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    last = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]  # last index of each distinct score
    tp_t, k_t = tp[last], last + 1
    prec, rec = tp_t / k_t, tp_t / npos
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    return float(auc), ap


def _rankdata(a):
    from scipy.stats import rankdata

    return rankdata(a)


def cldice(pred, gt, region):
    sp = skeletonize(pred & region)
    sg = skeletonize(gt & region)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return float(2 * tprec * tsens / max(tprec + tsens, 1e-9))


def betti_errors(pred, gtc):
    """Patch Betti errors."""
    wins = [tuple(w) for w in gtc["wins"]]
    if not wins:
        return dict(betti0_err=np.nan, betti1_err=np.nan, betti1_excess=np.nan, betti1_missing=np.nan)
    pb = window_betti(pred, gtc["region"], wins)
    d = pb - gtc["gt_betti"]
    d1 = d[:, 1]
    return dict(
        betti0_err=float(np.abs(d[:, 0]).mean()),
        betti1_err=float(np.abs(d1).mean()),
        betti1_excess=float(np.maximum(d1, 0).mean()),
        betti1_missing=float(np.maximum(-d1, 0).mean()),
    )


def whole_betti(pred, gt, region):
    bp, bg = betti(np.pad(pred & region, 1)), betti(np.pad(gt & region, 1))
    return dict(betti0_err_whole=abs(bp[0] - bg[0]), betti1_err_whole=abs(bp[1] - bg[1]))


def extension(pred_skel, gt_dil, region, gt2_dil=None):
    s = pred_skel & region
    n, lab = cv2.connectedComponents(s.astype(np.uint8), connectivity=8)
    touch = np.zeros(n, bool)
    touch[np.unique(lab[s & gt_dil])] = True
    touch[0] = False
    outside = s & ~gt_dil
    E = outside & touch[lab]
    frag = s & ~touch[lab]
    out = dict(extension_px=float(E.sum()), fragment_px=float(frag.sum()))
    if gt2_dil is not None:
        e2 = float((E & gt2_dil).sum())
        out.update(
            ext_obs2_px=e2,
            ext_none_px=float(E.sum()) - e2,
            ext_obs2_ratio=e2 / float(E.sum()) if E.sum() else np.nan,
        )
    return out


def skeleton_pr(pred_skel, gtc, tol=SKEL_TOL):
    gs = gtc["gt_skel"]
    ps = pred_skel & gtc["region"]
    dp, dg = dist_to(ps), dist_to(gs)
    return dict(
        skel_recall=float((dp[gs] <= tol).mean()) if gs.any() else np.nan,
        skel_precision=float((dg[ps] <= tol).mean()) if ps.any() else np.nan,
    )


def pred_junctions(pred, region):
    G = build_graph(pred.astype(np.uint8))
    js = [
        dict(centroid=j.centroid, kind=j.kind) for j in G.junctions if j.kind in ("crossing", "bifurcation")
    ]
    js = merge_junctions(js)
    return [j for j in js if region[int(round(j["centroid"][0])), int(round(j["centroid"][1]))]]


def match_junctions(pj, gj, radius=JUNC_MATCH):
    if not pj or not gj:
        return []
    a = np.array([j["centroid"] for j in pj], float)
    b = np.array([j["centroid"] for j in gj], float)
    D = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    C = np.where(D <= radius, D, 1e6)
    r, c = linear_sum_assignment(C)
    return [(i, k) for i, k in zip(r, c) if D[i, k] <= radius]


def junction_scores(pred, gtc):
    pj, gj = pred_junctions(pred, gtc["region"]), gtc["junctions"]
    m = match_junctions(pj, gj)
    tp = len(m)
    P, R = tp / max(len(pj), 1), tp / max(len(gj), 1)
    out = dict(
        junction_F1=2 * P * R / max(P + R, 1e-9) if (pj or gj) else np.nan,
        n_junction_pred=len(pj),
        n_junction_gt=len(gj),
    )
    f1s = []
    for kind in ("crossing", "bifurcation"):
        tpk = sum(1 for i, k in m if pj[i]["kind"] == kind and gj[k]["kind"] == kind)
        npk = sum(j["kind"] == kind for j in pj)
        ngk = sum(j["kind"] == kind for j in gj)
        out[f"{kind}_recall"] = tpk / ngk if ngk else np.nan
        if npk or ngk:
            f1s.append(2 * tpk / max(npk + ngk, 1))
    out["junction_type_F1"] = float(np.mean(f1s)) if f1s else np.nan
    hit = {k for i, k in m if pj[i]["kind"] == "crossing"}
    crossings = [
        dict(angle=gj[k].get("angle"), hit=k in hit) for k in range(len(gj)) if gj[k]["kind"] == "crossing"
    ]
    return out, crossings


def lesion_fp_rate(pred, lesion, gt=None, erode=2):
    L = lesion > 0
    if erode > 0:
        L = ndi.binary_erosion(L, np.ones((2 * erode + 1, 2 * erode + 1)))
    if gt is not None:
        L &= ~(gt > 0)
    return float(pred[L].mean()) if L.any() else np.nan


def recall_zones(pred, gt_skel, lesion, region, tol=SKEL_TOL, near=10.0, far=30.0):
    """GT centreline pixel recalled if the prediction lies within 2 px."""
    d_pred = dist_to(pred)
    rec = d_pred <= tol
    dl = dist_to(lesion)
    zones = dict(under=lesion > 0, near=(dl > 0) & (dl <= near), far=dl > far)
    out = {}
    for z, m in zones.items():
        sel = gt_skel & region & m
        out[f"recall_{z}"] = float(rec[sel].mean()) if sel.any() else np.nan
        out[f"n_{z}"] = int(sel.sum())
    return out


def recall_at_ends(pred, gt_skel, ends, region, tol=SKEL_TOL):
    """Centreline recall at 0-4, 4-8, 8-16 px from true vessel ends vs more than 32 px from any end."""
    out = {}
    if len(ends) == 0:
        return {f"end_recall_{k}": np.nan for k in ("0_4", "4_8", "8_16", "far32")}
    m = np.zeros_like(gt_skel)
    m[ends[:, 0], ends[:, 1]] = True
    d = dist_to(m)
    rec = dist_to(pred) <= tol
    s = gt_skel & region
    for name, lo, hi in (("0_4", 0, 4), ("4_8", 4, 8), ("8_16", 8, 16), ("far32", 32, np.inf)):
        sel = s & (d >= lo) & (d < hi)
        out[f"end_recall_{name}"] = float(rec[sel].mean()) if sel.any() else np.nan
    return out


def geometry(o, r, gtc):
    """Head accuracy on GT centreline single-orientation pixels (outside junction discs)."""
    if o is None or "angles" not in gtc:
        return {}
    ang = gtc["angles"]
    single = (
        (gtc["gt_skel"]) & ~np.isnan(ang[..., 0]) & np.isnan(ang[..., 1]) & ~gtc["junction_disc"].astype(bool)
    )
    out = {}
    if single.any():
        phi, _ = dominant_angle(o)
        out["angle_err_deg"] = float(np.degrees(np.median(angle_diff(phi[single], ang[..., 0][single]))))
        rt = gtc["radius"][single]
        ok = rt > 0
        if ok.any():
            out["radius_mae_px"] = float(np.mean(np.abs(r[single][ok] - rt[ok])))
    jd = gtc["junction_disc"].astype(bool) & gtc["gt"]
    if jd.any():
        out["junction_two_bins_share"] = float(two_peaks(o[:, jd]).mean())
    if single.any():
        out["segment_two_bins_share"] = float(two_peaks(o[:, single]).mean())
    return out


def two_peaks(o_pix, thr=0.5, min_sep_deg=30.0):
    K = o_pix.shape[0]
    on = o_pix > thr
    min_sep = int(np.ceil(min_sep_deg / (180.0 / K) - 1e-9))
    res = np.zeros(o_pix.shape[1], bool)
    for i in range(K):
        for j in range(i + 1, K):
            d = min(j - i, K - (j - i))
            if d >= min_sep:
                res |= on[i] & on[j]
    return res


def reliability(o, o_star, mask, bins=10):
    """Predicted occupancy vs observed (target >= 0.5) per occupancy bin, over pixels in mask."""
    p = o[:, mask].ravel()
    y = (o_star[:, mask] >= 0.5).ravel()
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return (
        np.bincount(idx, p, bins),
        np.bincount(idx, y.astype(float), bins),
        np.bincount(idx, minlength=bins),
    )


def compute_all(prob, thr, gtc, o=None, r=None, lesion_fp_mask=None):
    """All per-image metrics."""
    fov, region, gt = gtc["fov"], gtc["region"], gtc["gt"]
    pred = (prob >= thr) & fov
    row = conventional(pred, prob, gt, fov)
    row["clDice"] = cldice(pred, gt, region)
    row.update(betti_errors(pred, gtc))
    row.update(whole_betti(pred, gt, region))
    ps = skeletonize(pred & region)
    row.update(extension(ps, gtc["gt_dil"], region, gtc.get("gt2_dil")))
    row.update(skeleton_pr(ps, gtc))
    js, crossings = junction_scores(pred, gtc)
    row.update(js)
    row.update(recall_at_ends(pred, gtc["gt_skel"], gtc["ends"], region))
    if "lesion" in gtc:
        row["lesion_fp_rate"] = lesion_fp_rate(pred, gtc["lesion"], gt)
        row.update(recall_zones(pred, gtc["gt_skel"], gtc["lesion"], region))
    if lesion_fp_mask is not None:
        row["lesion_fp_rate"] = lesion_fp_rate(pred, lesion_fp_mask, None, erode=0)
    row.update(geometry(o, r, gtc))
    return row, dict(crossings=crossings, pred=pred)


def pooled_f1_threshold(pos_hist, neg_hist):
    tp = np.cumsum(pos_hist[::-1])[::-1]
    fp = np.cumsum(neg_hist[::-1])[::-1]
    fn = pos_hist.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    k = int(np.argmax(f1))
    return k / len(pos_hist), float(f1[k])

"""Headless evaluation of the calibrated UWB range models on the test dataset.

Computes the range-error RMSE of models A, B and C (paper Table I) with the
same geometry and real spherical harmonics as python/plot_error_histogram.py,
which only plots the histograms. Optionally saves the histogram figure.

Usage:
  python3 eval_model_test.py --test <parsed_test_dataset> \
      --a_dir <calib A> --b_dir <calib B> --c_dir <calib C> [--fig out.png]
"""
import argparse
import math
import os
import sys

import numpy as np
import pyquaternion
from scipy.special import lpmv, gammaln

sys.path.insert(0, os.path.join(os.environ.get(
    "INROL_ROOT", "/opt/inrol_uwb_localization"), "python"))
from utils import text  # noqa: E402  (upstream helper module)


def real_sph_harm(l, m, theta, phi):
    """Real spherical harmonics with the same convention as upstream.

    Upstream legendre() includes the Condon-Shortley phase (-1)^m and then
    multiplies by sign=(-1)^m again for m != 0, so the two cancel. scipy's
    lpmv also includes the Condon-Shortley phase, hence the same result.
    """
    am = abs(m)
    x = np.cos(theta)
    norm = math.sqrt((2.0 * l + 1.0) / (4.0 * math.pi)
                     * math.exp(gammaln(l - am + 1) - gammaln(l + am + 1)))
    plm = lpmv(am, l, x)
    if m == 0:
        return norm * plm
    sign = -1.0 if am % 2 else 1.0
    if m > 0:
        return sign * math.sqrt(2.0) * norm * plm * np.cos(m * phi)
    return sign * math.sqrt(2.0) * norm * plm * np.sin(-m * phi)


def bias(coeffs_tag, coeffs_anc, tag_the, tag_phi, anc_the, anc_phi):
    out = np.full_like(tag_the, coeffs_tag[0] * real_sph_harm(0, 0, 0.0, 0.0))
    for i in range(1, len(coeffs_tag)):
        l = int(math.floor(math.sqrt(i)))
        m = (i - l * l) - l
        out += coeffs_tag[i] * real_sph_harm(l, m, tag_the, tag_phi)
        out += coeffs_anc[i] * real_sph_harm(l, m, anc_the, anc_phi)
    return out


def geometry(test_dir):
    uts, uids, urs = text.readUWBData(os.path.join(test_dir, "uwb.txt"))
    tts, tt, tq = text.readTimestampAndPose(
        os.path.join(test_dir, "tag_pose.txt"))
    ids, axs, ays, azs, aqx, aqy, aqz, aqw = text.readAnchorPoses(
        os.path.join(test_dir, "anchor.txt"))
    tts = np.asarray(tts)
    rng, tth, tph, ath, aph = [], [], [], [], []
    for ts, aid, v in zip(uts, uids, urs):
        if ts < tts[0] or ts >= tts[-1]:
            continue
        k = int(np.searchsorted(tts, ts, side="right")) - 1
        u = (ts - tts[k]) / (tts[k + 1] - tts[k])
        p = (1.0 - u) * np.asarray(tt[k]) + u * np.asarray(tt[k + 1])
        q0 = pyquaternion.Quaternion(tq[k][3], tq[k][0], tq[k][1], tq[k][2])
        q1 = pyquaternion.Quaternion(
            tq[k + 1][3], tq[k + 1][0], tq[k + 1][1], tq[k + 1][2])
        q = pyquaternion.Quaternion.slerp(q0, q1, amount=u)
        j = ids.index(aid)
        aq = pyquaternion.Quaternion(aqw[j], aqx[j], aqy[j], aqz[j])
        ray = np.array([axs[j], ays[j], azs[j]]) - p
        r = np.linalg.norm(ray)
        rt = q.rotation_matrix.T @ ray
        ra = -aq.rotation_matrix.T @ ray
        rng.append(v - r)
        tth.append(math.acos(rt[2] / r))
        tph.append(math.atan2(rt[1], rt[0]))
        ath.append(math.acos(ra[2] / r))
        aph.append(math.atan2(ra[1], ra[0]))
    return [np.asarray(a) for a in (rng, tth, tph, ath, aph)]


def evaluate(test_dir, a_dir, b_dir, c_dir):
    err_a, tth, tph, ath, aph = geometry(test_dir)
    res = {"n": int(err_a.size)}
    for name, d in (("A", a_dir), ("B", b_dir), ("C", c_dir)):
        sigma, gamma = text.readModelParam(
            os.path.join(d, "uncertainty_param.txt"), name)
        if name == "A":
            e = err_a
        else:
            ct = text.readSphHarmCoeffs(os.path.join(d, "tag_coeffs.txt"))
            ca = text.readSphHarmCoeffs(os.path.join(d, "anchor_coeffs.txt"))
            e = err_a - bias(ct, ca, tth, tph, ath, aph)
        res[name] = {"sigma": sigma, "gamma": gamma,
                     "rmse": float(np.sqrt(np.mean(e ** 2))),
                     "errors": e}
    return res


def save_figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(6, 6), sharex=True)
    for ax, name in zip(axes, ("A", "B", "C")):
        ax.hist(res[name]["errors"], bins=100, range=(-0.5, 0.5),
                density=True, alpha=0.5)
        ax.set_ylabel("model " + name)
    axes[-1].set_xlabel("UWB range measurement error [m]")
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--a_dir", required=True)
    ap.add_argument("--b_dir", required=True)
    ap.add_argument("--c_dir", required=True)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()
    res = evaluate(args.test, args.a_dir, args.b_dir, args.c_dir)
    for name in ("A", "B", "C"):
        r = res[name]
        print("model %s: sigma=%.3f gamma=%s test RMSE=%.1f cm (n=%d)" % (
            name, r["sigma"],
            "-" if r["gamma"] is None else "%.3f" % r["gamma"],
            100.0 * r["rmse"], res["n"]))
    if args.fig:
        save_figure(res, args.fig)


if __name__ == "__main__":
    main()

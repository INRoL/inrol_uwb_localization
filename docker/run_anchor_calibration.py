"""Headless anchor self-calibration (paper Sec. V-B, Table II).

For each environment in ENVS (default "1 2"):
  COLMAP SfM on the bundled images (CPU), parse_colmap_result,
  match_spline_to_colmap_trajectory, scale_matching_trajectory_using_uwb,
  then full_batch_optimization + align_estimated_results for each model in
  MODELS (default "A B C"), and the anchor position / orientation RMSE against
  the bundled mocap anchor poses (same formula as python/plot_anchor_poses.py).

Environment: OUT_DIR (default: a new temporary directory), ENVS, MODELS,
TOL_CM (default 3.0).
"""
import glob
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import pyquaternion
from scipy.spatial.transform import Rotation

ROOT = os.environ.get("INROL_ROOT", "/opt/inrol_uwb_localization")
sys.path.insert(0, os.path.join(ROOT, "docker"))
sys.path.insert(0, os.path.join(ROOT, "python"))
import run_demo  # noqa: E402
from utils import text  # noqa: E402

VOCAB = "/opt/colmap_vocab/vocab_tree_flickr100K_words256K.bin"
PAPER_T2 = {1: {"A": (14.9, None), "B": (9.2, 30.3), "C": (8.7, 30.4)},
            2: {"A": (15.9, None), "B": (9.2, 29.5), "C": (8.4, 38.9)}}


def set_ini(path, key, value):
    with open(path) as fh:
        lines = fh.read().splitlines()
    with open(path, "w") as fh:
        for ln in lines:
            if ln.split("=", 1)[0] == key:
                ln = "%s=%s" % (key, value)
            fh.write(ln + "\n")


def drop_unknown_options(path, command):
    """Adapt an upstream COLMAP ini file to the installed COLMAP version.

    The upstream configs were written for an older COLMAP. COLMAP 3.9 moved
    the two-view geometry options from SiftMatching.* to TwoViewGeometry.*
    (moved here with their values) and rejects unknown options (dropped
    here). Moved and dropped options are printed.
    """
    proc = subprocess.run(["colmap", command, "--help"], capture_output=True,
                          text=True, check=False)
    known = set()
    for ln in (proc.stdout + proc.stderr).splitlines():
        ln = ln.strip()
        if ln.startswith("--"):
            known.add(ln[2:].split()[0])
    section, kept, moved, dropped = "", [], [], []
    with open(path) as fh:
        for ln in fh.read().splitlines():
            if ln.startswith("["):
                section = ln.strip("[]") + "."
                kept.append(ln)
                continue
            name, _, value = ln.partition("=")
            if section + name in known:
                kept.append(ln)
            elif "TwoViewGeometry." + name in known:
                moved.append((name, value))
            else:
                dropped.append(section + name)
    if moved:
        kept.append("[TwoViewGeometry]")
        kept += ["%s=%s" % nv for nv in moved]
    with open(path, "w") as fh:
        fh.write("\n".join(kept) + "\n")
    if moved:
        print("[anchor_calib] %s: moved to TwoViewGeometry: %s" % (
            command, ", ".join(n for n, _ in moved)), flush=True)
    if dropped:
        print("[anchor_calib] %s: dropped options unknown to this COLMAP: %s"
              % (command, ", ".join(dropped)), flush=True)


def anchor_rmse(gt_file, est_file):
    gi, gx, gy, gz, gqx, gqy, gqz, gqw = text.readAnchorPoses(gt_file)
    ei, ex, ey, ez, eqx, eqy, eqz, eqw = text.readAnchorPoses(est_file)
    est = {i: k for k, i in enumerate(ei)}
    ep, eo = [], []
    for k, aid in enumerate(gi):
        j = est[aid]
        ep.append((gx[k] - ex[j]) ** 2 + (gy[k] - ey[j]) ** 2
                  + (gz[k] - ez[j]) ** 2)
        r1 = pyquaternion.Quaternion(gqw[k], gqx[k], gqy[k], gqz[k])
        r2 = pyquaternion.Quaternion(eqw[j], eqx[j], eqy[j], eqz[j])
        th = Rotation.from_matrix(
            r1.rotation_matrix @ r2.rotation_matrix.T).as_rotvec()
        eo.append(float(np.sum(th ** 2)))
    return 100.0 * math.sqrt(np.mean(ep)), math.degrees(
        math.sqrt(np.mean(eo)))


def colmap(out, env):
    prj = os.path.join(out, "env%d_colmap" % env)
    os.makedirs(prj, exist_ok=True)
    link = os.path.join(prj, os.path.basename(VOCAB))
    if not os.path.exists(link):
        os.symlink(VOCAB, link)
    imgdir = os.path.join(run_demo.EX, "anchor_self_calibration%d" % env,
                          "parsed_dataset", "img")
    run_demo.run(["python3", os.path.join(ROOT, "python",
                                          "create_colmap_prj.py"),
                  "--imgdir", imgdir,
                  "--param", os.path.join(run_demo.EX, "config",
                                          "parameter.yaml"),
                  "--outdir", prj],
                 os.path.join(out, "env%d_create_colmap_prj.log" % env))
    fe = os.path.join(prj, "feature_extractor_config.ini")
    sm = os.path.join(prj, "sequential_matcher_config.ini")
    mp = os.path.join(prj, "mapper_config.ini")
    # CPU only (the authors' configs ask for SiftGPU); 3 threads.
    set_ini(fe, "use_gpu", "false")
    set_ini(fe, "num_threads", "3")
    set_ini(sm, "use_gpu", "false")
    set_ini(sm, "num_threads", "3")
    set_ini(mp, "num_threads", "3")
    drop_unknown_options(fe, "feature_extractor")
    drop_unknown_options(sm, "sequential_matcher")
    drop_unknown_options(mp, "mapper")
    db = os.path.join(prj, "database.db")
    steps = [("database_creator", ["--database_path", db]),
             ("feature_extractor", ["--project_path", fe]),
             ("sequential_matcher", ["--project_path", sm]),
             ("mapper", ["--project_path", mp])]
    for name, args in steps:
        run_demo.run(["colmap", name] + args,
                     os.path.join(out, "env%d_colmap_%s.log" % (env, name)))
    models = sorted(glob.glob(os.path.join(prj, "output", "*")))
    print("[anchor_calib] env%d COLMAP models: %s" % (
        env, [os.path.basename(m) for m in models]), flush=True)
    txt = run_demo.run(
        ["colmap", "model_analyzer", "--path",
         os.path.join(prj, "output", "0")],
        os.path.join(out, "env%d_colmap_model_analyzer.log" % env))
    for ln in txt.splitlines():
        if "Registered images" in ln or "Points" in ln or "error" in ln:
            print("[anchor_calib]   " + ln.strip(), flush=True)


def main():
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="inrol_anc_")
    os.makedirs(out, exist_ok=True)
    envs = [int(e) for e in os.environ.get("ENVS", "1 2").split()]
    models = os.environ.get("MODELS", "A B C").split()
    tol = float(os.environ.get("TOL_CM", "3.0"))
    print("[anchor_calib] outputs in " + out, flush=True)
    dirs = {e: run_demo.write_dirs(out, e) for e in envs}
    bin_ = run_demo.BIN
    for m in ("A", "B", "C"):
        if not os.path.exists(os.path.join(out, "calib_" + m,
                                           "uncertainty_param.txt")):
            run_demo.run([os.path.join(bin_, "model_calibration"),
                          dirs[envs[0]], m],
                         os.path.join(out, "model_calibration_%s.log" % m))
    res = {}
    for env in envs:
        colmap(out, env)
        for app in ("parse_colmap_result", "match_spline_to_colmap_trajectory",
                    "scale_matching_trajectory_using_uwb"):
            run_demo.run([os.path.join(bin_, app), dirs[env]],
                         os.path.join(out, "env%d_%s.log" % (env, app)))
        for m in models:
            for app in ("full_batch_optimization", "align_estimated_results"):
                run_demo.run([os.path.join(bin_, app), dirs[env], m],
                             os.path.join(out, "env%d_%s_%s.log" % (
                                 env, app, m)))
            est = os.path.join(out, "env%d_batch_%s" % (env, m),
                               "aligned_anchor_poses.txt")
            gt = os.path.join(run_demo.EX, "anchor_self_calibration%d" % env,
                              "parsed_dataset", "anchor.txt")
            res[(env, m)] = anchor_rmse(gt, est)
            print("[anchor_calib] env%d model %s: anchor position RMSE %.1f cm,"
                  " orientation RMSE %.1f deg" % ((env, m) + res[(env, m)]),
                  flush=True)
    ok = True
    print("\n[anchor_calib] Table II (ours / paper)")
    for env in envs:
        for m in models:
            p, o = res[(env, m)]
            pp, po = PAPER_T2[env][m]
            print("[anchor_calib]   env%d %s position %.1f / %.1f cm, "
                  "orientation %.1f / %s deg" % (
                      env, m, p, pp, o, "-" if po is None else "%.1f" % po))
        if "C" in models:
            good = abs(res[(env, "C")][0] - PAPER_T2[env]["C"][0]) <= tol
            if "A" in models:
                good &= res[(env, "C")][0] < res[(env, "A")][0]
            ok &= good
    summary = "; ".join("env%d C %.1f cm (paper %.1f)" % (
        e, res[(e, "C")][0], PAPER_T2[e]["C"][0]) for e in envs
        if (e, "C") in res)
    print("\n[anchor_calib] RESULT: %s (%s)" % ("PASS" if ok else "FAIL",
                                                 summary))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Headless anchor self-calibration (paper Sec. V-B, Table II) and filtering
with the self-calibrated anchors (Table III, "calibrated" columns).

Stage "colmap", for each environment in ENVS (default "1 2"):
  COLMAP SfM on the bundled images (database_creator, feature_extractor,
  sequential_matcher, mapper), with the authors' options.
Stage "chain", for each environment:
  parse_colmap_result, match_spline_to_colmap_trajectory,
  scale_matching_trajectory_using_uwb, then full_batch_optimization +
  align_estimated_results for each model in MODELS (default "A B C"), and the
  anchor position / orientation RMSE against the bundled mocap anchor poses
  (same formula as python/plot_anchor_poses.py). If the binary
  filtering_state_estimation_calibrated exists (Dockerfile.anchor_calib_gpu)
  and all three models ran, the five filters are then run with the
  self-calibrated anchors of their model, and with the ground-truth anchors
  for reference.

Environment:
  STAGE           colmap | chain | all (default all)
  OUT_DIR         output directory shared by the stages (default: a new
                  temporary directory, only useful with STAGE=all)
  ENVS, MODELS    environments and models to run
  COLMAP_USE_GPU  true | false (default false): SIFT extraction/matching
  JOBS            models optimised side by side (default 3)
  TOL_CM          Table II tolerance on model C, cm (default 3.0)
  TOL3_CM         Table III calibrated tolerance, cm (default 2.0)
"""
import concurrent.futures
import glob
import math
import os
import re
import subprocess
import sys
import tempfile
import time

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
# Table III, "calibrated" columns (cm)
PAPER_T3_CAL = {1: {"A": 16.9, "AH": 15.7, "B": 14.2, "BH": 12.4, "C": 10.7},
                2: {"A": 19.9, "AH": 18.5, "B": 17.3, "BH": 15.3, "C": 13.6}}
CAL_BIN = os.path.join(run_demo.BIN, "filtering_state_estimation_calibrated")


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
    # The authors' configs ask for SiftGPU; COLMAP_USE_GPU selects it here
    # (needs a CUDA build of COLMAP and --gpus all). 3 threads.
    gpu = os.environ.get("COLMAP_USE_GPU", "false").lower()
    gpu = "true" if gpu in ("1", "true", "yes") else "false"
    print("[anchor_calib] env%d COLMAP SIFT use_gpu=%s" % (env, gpu),
          flush=True)
    set_ini(fe, "use_gpu", gpu)
    set_ini(fe, "num_threads", "3")
    set_ini(sm, "use_gpu", gpu)
    set_ini(sm, "num_threads", "3")
    set_ini(mp, "num_threads", "3")
    # Progress to the per-step log files (upstream: log_to_stderr=false).
    for ini in (fe, sm, mp):
        set_ini(ini, "log_to_stderr", "true")
    drop_unknown_options(fe, "feature_extractor")
    drop_unknown_options(sm, "sequential_matcher")
    drop_unknown_options(mp, "mapper")
    db = os.path.join(prj, "database.db")
    steps = [("database_creator", ["--database_path", db]),
             ("feature_extractor", ["--project_path", fe]),
             ("sequential_matcher", ["--project_path", sm]),
             ("mapper", ["--project_path", mp])]
    for name, args in steps:
        t0 = time.time()
        run_demo.run(["colmap", name] + args,
                     os.path.join(out, "env%d_colmap_%s.log" % (env, name)))
        print("[anchor_calib] env%d colmap %s: %.1f min" % (
            env, name, (time.time() - t0) / 60.0), flush=True)
    models = sorted(glob.glob(os.path.join(prj, "output", "*")))
    print("[anchor_calib] env%d COLMAP models: %s" % (
        env, [os.path.basename(m) for m in models]), flush=True)
    for mdl in models:
        name = os.path.basename(mdl)
        txt = run_demo.run(
            ["colmap", "model_analyzer", "--path", mdl],
            os.path.join(out, "env%d_colmap_model_analyzer_%s.log" % (
                env, name)))
        for ln in txt.splitlines():
            if ("Registered images" in ln or "Points" in ln
                    or "reprojection error" in ln):
                print("[anchor_calib]   model %s: %s" % (
                    name, ln.strip().split("] ")[-1]), flush=True)


def filter_rmse(binary, dirs, flt, log):
    txt = run_demo.run([binary, dirs, flt], log)
    mm = re.findall(r"Position RMSE: ([0-9.eE+-]+|nan|inf)", txt)
    return 100.0 * float(mm[-1]) if mm else float("nan")


def calibrated_filters(out, env, dirs):
    """Table III: five filters with self-calibrated and ground-truth anchors.

    The calibrated binary is the upstream app with use_calibrated_anchor set
    to true; it reads <optimized_result_X>/aligned_anchor_poses.txt.
    """
    with open(dirs) as fh:
        txt = fh.read()
    dirs_cal = dirs.replace(".yaml", "_calibrated.yaml")
    with open(dirs_cal, "w") as fh:
        fh.write(txt.replace("env%d_kf_" % env, "env%d_kfcal_" % env))
    res = {}
    for f in run_demo.FILTERS:
        cal = filter_rmse(CAL_BIN, dirs_cal, f, os.path.join(
            out, "filter_calibrated_env%d_%s.log" % (env, f)))
        gt = filter_rmse(
            os.path.join(run_demo.BIN, "filtering_state_estimation"), dirs, f,
            os.path.join(out, "filter_env%d_%s.log" % (env, f)))
        res[f] = (cal, gt)
        print("[anchor_calib] env%d filter %-2s position RMSE: calibrated "
              "anchors %.1f cm, ground-truth anchors %.1f cm" % (
                  env, f, cal, gt), flush=True)
    return res


def batch_model(out, dirs, env, model):
    for app in ("full_batch_optimization", "align_estimated_results"):
        run_demo.run([os.path.join(run_demo.BIN, app), dirs, model],
                     os.path.join(out, "env%d_%s_%s.log" % (env, app, model)))


def main():
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="inrol_anc_")
    os.makedirs(out, exist_ok=True)
    stage = os.environ.get("STAGE", "all")
    envs = [int(e) for e in os.environ.get("ENVS", "1 2").split()]
    models = os.environ.get("MODELS", "A B C").split()
    tol = float(os.environ.get("TOL_CM", "3.0"))
    tol3 = float(os.environ.get("TOL3_CM", "2.0"))
    jobs = max(1, int(os.environ.get("JOBS", "3")))
    print("[anchor_calib] stage %s, outputs in %s" % (stage, out), flush=True)
    dirs = {e: run_demo.write_dirs(out, e) for e in envs}
    bin_ = run_demo.BIN
    if stage in ("colmap", "all"):
        for env in envs:
            colmap(out, env)
    if stage == "colmap":
        print("[anchor_calib] COLMAP stage done; run STAGE=chain next")
        return 0
    for m in ("A", "B", "C"):
        if not os.path.exists(os.path.join(out, "calib_" + m,
                                           "uncertainty_param.txt")):
            run_demo.run([os.path.join(bin_, "model_calibration"),
                          dirs[envs[0]], m],
                         os.path.join(out, "model_calibration_%s.log" % m))
    do_t3 = os.path.exists(CAL_BIN) and set(models) >= {"A", "B", "C"}
    res, t3 = {}, {}
    for env in envs:
        for app in ("parse_colmap_result", "match_spline_to_colmap_trajectory",
                    "scale_matching_trajectory_using_uwb"):
            run_demo.run([os.path.join(bin_, app), dirs[env]],
                         os.path.join(out, "env%d_%s.log" % (env, app)))
        # The models are independent single-threaded processes: run up to
        # JOBS of them side by side.
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(lambda m, e=env: batch_model(out, dirs[e], e, m),
                          models))
        for m in models:
            est = os.path.join(out, "env%d_batch_%s" % (env, m),
                               "aligned_anchor_poses.txt")
            gt = os.path.join(run_demo.EX, "anchor_self_calibration%d" % env,
                              "parsed_dataset", "anchor.txt")
            res[(env, m)] = anchor_rmse(gt, est)
            print("[anchor_calib] env%d model %s: anchor position RMSE %.1f cm,"
                  " orientation RMSE %.1f deg" % ((env, m) + res[(env, m)]),
                  flush=True)
        if do_t3:
            t3[env] = calibrated_filters(out, env, dirs[env])

    ok2 = "C" in models
    print("\n[anchor_calib] Table II (ours / paper; tolerance on model C "
          "%.1f cm)" % tol)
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
            print("[anchor_calib]   env%d: %s" % (
                env, "ok" if good else "OUT"))
            ok2 &= bool(good)
    summary = "; ".join("env%d C %.1f cm (paper %.1f)" % (
        e, res[(e, "C")][0], PAPER_T2[e]["C"][0]) for e in envs
        if (e, "C") in res)
    print("[anchor_calib] TABLE II RESULT: %s (%s)" % (
        "PASS" if ok2 else "FAIL", summary))

    ok3 = do_t3
    if do_t3:
        print("\n[anchor_calib] Table III (position RMSE cm; calibrated "
              "anchors ours / paper, tolerance %.1f cm; ground-truth anchors "
              "for reference)" % tol3)
        for env in envs:
            for f in run_demo.FILTERS:
                cal, gt = t3[env][f]
                d = cal - PAPER_T3_CAL[env][f]
                good = abs(d) <= tol3
                ok3 &= bool(good)
                print("[anchor_calib]   env%d %-2s calibrated %5.1f / %5.1f "
                      "diff %+5.1f %s   (ground truth %5.1f / %5.1f)" % (
                          env, f, cal, PAPER_T3_CAL[env][f], d,
                          "ok" if good else "OUT", gt,
                          run_demo.PAPER_T3[env][f]))
            best = min(run_demo.FILTERS, key=lambda k: t3[env][k][0])
            print("[anchor_calib]   env%d best filter (calibrated): %s" % (
                env, best))
            ok3 &= best == "C"
        summary3 = "; ".join("env%d A/AH/B/BH/C %s cm" % (
            e, "/".join("%.1f" % t3[e][f][0] for f in run_demo.FILTERS))
            for e in envs)
        print("[anchor_calib] TABLE III CALIBRATED RESULT: %s (%s)" % (
            "PASS" if ok3 else "FAIL", summary3))
    else:
        print("\n[anchor_calib] TABLE III CALIBRATED RESULT: not run (needs "
              "Dockerfile.anchor_calib_gpu and MODELS=\"A B C\")")
    ok = ok2 and (ok3 or not do_t3)
    print("\n[anchor_calib] RESULT: %s (envs %s; Table II %s, Table III "
          "calibrated %s)" % (
              "PASS" if ok else "FAIL", " ".join(str(e) for e in envs),
              "PASS" if ok2 else "FAIL",
              ("PASS" if ok3 else "FAIL") if do_t3 else "not run"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

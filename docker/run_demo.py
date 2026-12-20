"""Headless demo: UWB model calibration (Table I) and filtering (Table III).

1. Calibrates measurement models A, B and C on example/model_calibration.
2. Evaluates them on example/model_test (paper Table I).
3. Runs the five filters A, AH, B, BH, C on example/filtering_state_estimation1
   and 2 with ground-truth anchor poses (paper Table III, "ground truth").
4. Prints a table next to the paper's numbers and
   "[demo] RESULT: PASS|FAIL".

Environment:
  INROL_ROOT  repository root inside the image
  OUT_DIR     output directory (default: a new temporary directory)
  TOL_CM      tolerance for the Table III check, cm (default 2.0)
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.environ.get("INROL_ROOT", "/opt/inrol_uwb_localization")
sys.path.insert(0, os.path.join(ROOT, "docker"))
import eval_model_test  # noqa: E402

BIN = os.path.join(ROOT, "c++", "build", "app")
EX = os.path.join(ROOT, "example")

PAPER_T1 = {"A": (0.153, None, 15.5), "B": (0.127, None, 13.3),
            "C": (0.090, 0.048, 13.3)}
PAPER_T3 = {1: {"A": 17.5, "AH": 15.4, "B": 13.7, "BH": 12.1, "C": 9.7},
            2: {"A": 22.2, "AH": 20.9, "B": 17.3, "BH": 15.0, "C": 13.1}}
FILTERS = ("A", "AH", "B", "BH", "C")


def write_dirs(out, env):
    """project_directories.yaml with absolute paths, one per environment."""
    keys = {
        "config": os.path.join(EX, "config"),
        "parsed_cali_dataset": os.path.join(EX, "model_calibration",
                                            "parsed_dataset"),
        "parsed_test_dataset": os.path.join(EX, "model_test",
                                            "parsed_dataset"),
        "model_calibration_result_A": os.path.join(out, "calib_A"),
        "model_calibration_result_B": os.path.join(out, "calib_B"),
        "model_calibration_result_C": os.path.join(out, "calib_C"),
        "parsed_anchor_dataset": os.path.join(
            EX, "anchor_self_calibration%d" % env, "parsed_dataset"),
        "colmap_result": os.path.join(out, "env%d_colmap" % env, "output", "0"),
        "parsed_colmap_result": os.path.join(out, "env%d_parsed_colmap" % env),
        "scale_free_matched_bspline": os.path.join(out, "env%d_bspline" % env),
        "initial_guess_scaled_state": os.path.join(out, "env%d_scaled" % env),
        "anchor_prior": os.path.join(EX, "config",
                                     "anchor_prior%d.yaml" % env),
        "parsed_filter_dataset": os.path.join(
            EX, "filtering_state_estimation%d" % env, "parsed_dataset"),
    }
    for m in ("A", "B", "C"):
        keys["optimized_result_" + m] = os.path.join(
            out, "env%d_batch_%s" % (env, m))
    for f in FILTERS:
        keys["kalman_filter_result_" + f] = os.path.join(
            out, "env%d_kf_%s" % (env, f))
    path = os.path.join(out, "project_directories_env%d.yaml" % env)
    with open(path, "w") as fh:
        for k, v in keys.items():
            fh.write("%s: %s\n" % (k, v))
    return path


def run(cmd, log):
    print("[demo] $ " + " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                              check=False)
    with open(log) as fh:
        txt = fh.read()
    if proc.returncode != 0:
        print(txt[-3000:])
        raise SystemExit("[demo] RESULT: FAIL (%s exited %d)" % (
            cmd[0], proc.returncode))
    return txt


def main():
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="inrol_uwb_")
    os.makedirs(out, exist_ok=True)
    tol = float(os.environ.get("TOL_CM", "2.0"))
    print("[demo] outputs in " + out, flush=True)
    dirs = {e: write_dirs(out, e) for e in (1, 2)}

    for m in ("A", "B", "C"):
        txt = run([os.path.join(BIN, "model_calibration"), dirs[1], m],
                  os.path.join(out, "model_calibration_%s.log" % m))
        tail = [ln for ln in txt.splitlines() if "Termination" in ln
                or "Ceres Solver Report" in ln]
        print("[demo] calibration %s: %s" % (m, " | ".join(tail[-2:])))

    t1 = eval_model_test.evaluate(
        os.path.join(EX, "model_test", "parsed_dataset"),
        os.path.join(out, "calib_A"), os.path.join(out, "calib_B"),
        os.path.join(out, "calib_C"))
    eval_model_test.save_figure(t1, os.path.join(out, "error_histogram.png"))

    t3 = {1: {}, 2: {}}
    for env in (1, 2):
        for f in FILTERS:
            txt = run([os.path.join(BIN, "filtering_state_estimation"),
                       dirs[env], f],
                      os.path.join(out, "filter_env%d_%s.log" % (env, f)))
            mm = re.findall(r"Position RMSE: ([0-9.eE+-]+|nan|inf)", txt)
            t3[env][f] = 100.0 * float(mm[-1]) if mm else float("nan")
            print("[demo] env%d filter %-2s position RMSE %.1f cm" % (
                env, f, t3[env][f]), flush=True)

    print("\n[demo] Table I (test dataset, %d ranges)" % t1["n"])
    print("[demo]   model  sigma(ours/paper)  gamma(ours/paper)  "
          "RMSE cm (ours/paper)")
    for m in ("A", "B", "C"):
        ps, pg, pr = PAPER_T1[m]
        g = t1[m]["gamma"]
        print("[demo]   %-5s  %.3f / %.3f      %s / %s        %.1f / %.1f" % (
            m, t1[m]["sigma"], ps, "-" if g is None else "%.3f" % g,
            "-" if pg is None else "%.3f" % pg, 100 * t1[m]["rmse"], pr))

    ok = True
    print("\n[demo] Table III (position RMSE cm, ground-truth anchors; "
          "tolerance %.1f cm)" % tol)
    for env in (1, 2):
        for f in FILTERS:
            d = t3[env][f] - PAPER_T3[env][f]
            good = abs(d) <= tol
            ok &= good
            print("[demo]   env%d %-2s ours %5.1f  paper %5.1f  diff %+5.1f %s"
                  % (env, f, t3[env][f], PAPER_T3[env][f], d,
                     "ok" if good else "OUT"))
        best = min(FILTERS, key=lambda k: t3[env][k])
        print("[demo]   env%d best filter: %s" % (env, best))
        ok &= best == "C"

    summary = "; ".join(
        "env%d C %.1f cm (paper %.1f), A-EKF %.1f (paper %.1f)" % (
            e, t3[e]["C"], PAPER_T3[e]["C"], t3[e]["A"], PAPER_T3[e]["A"])
        for e in (1, 2))
    print("\n[demo] RESULT: %s (%s)" % ("PASS" if ok else "FAIL", summary))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

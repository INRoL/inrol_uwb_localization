---
venue: IROS
year: 2024
repo: INRoL__inrol_uwb_localization
url: https://github.com/INRoL/inrol_uwb_localization
commit: 40562b6
paper: UWB-Based Localization System Considering Antenna Anisotropy and NLOS/Multipath Conditions
languages: C++, Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py, docker/eval_model_test.py, docker/fix_eigen_auto.sh, docker/Dockerfile.anchor_calib, docker/run_anchor_calibration.py
base_image: ubuntu:24.04
gpu_required: "no"
data: bundled (example/ parsed UWB/IMU/mocap text files; images for anchor self-calibration)
demo: calibrates UWB range models A/B/C on the bundled calibration set, evaluates them on the test set (Table I) and runs the five Kalman filters on Env.1 and Env.2 with ground-truth anchors (Table III)
run_command: docker build --progress=plain -t osrr/inrol__inrol_uwb_localization:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/inrol__inrol_uwb_localization:demo
result: partial
result_detail: "bundled data, 3 identical runs: Table I sigma 0.154/0.127/0.090, gamma 0.048, test RMSE 15.5/13.3/13.3 cm (paper identical); Table III GT anchors Env1 A/AH/B/BH/C 17.5/15.4/13.7/12.1/9.7 cm (paper identical), Env2 22.1/20.9/17.3/15.0/13.8 (paper 22.2/20.9/17.3/15.0/13.1); demo PASS. Table II anchor self-calibration not reproduced (CPU COLMAP mapper >35 min, stopped)"
fixes: Ubuntu 24.04 for Ceres >= 2.1 (ceres::Manifold; 22.04 has 2.0); undeclared NLopt header (libnlopt-cxx-dev); build-time fix of dangling Eigen expression templates in the filter (auto of temporaries, ASan stack-use-after-scope) that made the Release build diverge (A 72.6 cm, AH NaN); headless evaluator for Table I (upstream script only plots); COLMAP 3.9 option renames (SiftMatching.* -> TwoViewGeometry.*, PBA options dropped) and CPU SIFT for the optional anchor stage
image_size: 1.0 GB (demo), 1.76 GB (anchor_calib)
build_minutes: 3
work_minutes: 120
date: "2026-12-19"
---

## Summary

Result: `partial`. Tables I and III (ground-truth anchors) reproduce the paper; Table II (anchor self-calibration) was not obtained.

The INRoL UWB localization code (IROS 2024) builds in an Ubuntu 24.04 image and reproduces the paper's Table I and Table III on the authors' bundled data. Measurement model calibration gives the paper's noise parameters to three decimals (sigma A 0.154, B 0.127, C 0.090, gamma 0.048) and the paper's test-set range RMSE (15.5 / 13.3 / 13.3 cm). With ground-truth anchors, the ten filter results of Table III match to 0.1 cm, except the proposed filter in Env. #2 (13.8 cm vs 13.1 cm). Model C is the best filter in both environments. Three runs (runs 2-4) gave identical numbers.

Getting there needed one real code fix. Several Eigen expressions are stored in `auto` variables that reference temporaries. AddressSanitizer reports stack-use-after-scope in `get_Sigmma1()`. With GCC 13 `-O3` the filter then diverges: model A gave 72.6 cm and the Huber filter NaN. `docker/fix_eigen_auto.sh` changes those variables to concrete matrix types in the image's copy of the sources (upstream files untouched). An `-O0` build without the fix gives the same numbers as the fixed Release build.

Table II (anchor self-calibration) was not reproduced. The optional COLMAP stage in `docker/Dockerfile.anchor_calib` runs feature extraction (about 2 min) and sequential matching (about 9 min) on CPU for Env. #1. The incremental mapper then ran 35 min on 3 CPUs without writing a model, and I stopped it at the time box. It is not part of the result.

## Repository

- C++17 library `c++/libinroluwb` (Ceres, Eigen, yaml-cpp, glog) with seven apps: `model_calibration`, the anchor self-calibration chain (`parse_colmap_result`, `match_spline_to_colmap_trajectory`, `scale_matching_trajectory_using_uwb`, `full_batch_optimization`, `align_estimated_results`) and `filtering_state_estimation`.
- Python helpers: COLMAP project creation (`python/create_colmap_prj.py`, adapted from RPG vision-based SLAM), plots (`plot_error_histogram.py`, `plot_anchor_poses.py`, `analyze_trajectories.py`), all ending in `plt.show()`.
- `example/`: six bundled datasets (model calibration, model test, anchor self-calibration Env. #1/#2 with 578 and 579 images, filtering Env. #1/#2), 667 MB checkout in total. `example/config/project_directories.yaml` selects Env. #1; the Env. #2 lines are commented out.
- The filter uses the ground-truth anchor poses: `use_calibrated_anchor = false` (`c++/app/filtering_state_estimation.cpp:61`). So the "calibrated" columns of Table III cannot be reproduced without editing upstream code; only the "ground truth" columns are targeted.
- Paper: closed access at IEEE (DOI 10.1109/IROS58592.2024.10802170). The PDF is on the lab site (https://www.inrol.snu.ac.kr/_files/ugd/0c0760_b96c14198c8b48c88181882aadb51096.pdf). Tables I-III were read from its text.

## Steps

0. Pass criterion, written before the first run (Table III, "ground truth" anchor columns, filter position RMSE on the bundled filtering datasets):
   - PASS if, in both Env. #1 and Env. #2, all five filters (A-EKF, A-Huber, B-EKF, B-Huber, C-proposed) give a position RMSE within ±2.0 cm of the paper's value (Env.1: 17.5/15.4/13.7/12.1/9.7 cm; Env.2: 22.2/20.9/17.3/15.0/13.1 cm) AND model C is the lowest of the five in each environment.
   - Secondary, reported but not part of PASS: Table I (test-set UWB range RMSE A 15.5 / B 13.3 / C 13.3 cm; sigma A 0.153, B 0.127, C 0.090, gamma 0.048).
   - Stretch target (separate image, written before its first run): Table II anchor self-calibration. PASS if, for each environment run, model C anchor position RMSE is within ±3.0 cm of the paper (Env.1 8.7 cm, Env.2 8.4 cm) and lower than model A's (paper A 14.9 / 15.9 cm). Orientation RMSE (paper B 30.3/29.5 deg, C 30.4/38.9 deg) reported only.
1. Read README, scripts, apps and the paper. No Dockerfile upstream. No training. Triage: classic C++ optimisation/filtering with bundled data, so in scope.
2. First image on `ubuntu:22.04` failed: `calibration.hpp:13: fatal error: nlopt.hpp: No such file or directory`. NLopt is included but neither used nor linked, so the fix was to add `libnlopt-cxx-dev`. The code also uses `ceres::Manifold` (`optimizer/match.cpp:21`, `optimizer/batch.cpp:83`), which needs Ceres >= 2.1, and Ubuntu 22.04 ships 2.0. Switched to `ubuntu:24.04` (Ceres 2.2, Eigen 3.4, GCC 13). The build then succeeded with `cmake --build -j3`.
3. Wrote `docker/run_demo.py`. It writes absolute-path `project_directories` files for Env. #1 and Env. #2 into `$OUT_DIR` (a `tempfile` directory by default), runs `model_calibration A|B|C` and evaluates Table I. It then runs `filtering_state_estimation` for A/AH/B/BH/C in both environments and parses `Position RMSE` (`filtering_state_estimation.cpp:104`). `docker/eval_model_test.py` computes the test-set range RMSE with the same interpolation, slerp and real spherical harmonics as `python/plot_error_histogram.py`, which only plots. My harmonics implementation (scipy `lpmv`) agrees with the upstream functions to 2.8e-15 over all 25 harmonics (checked in a throwaway container).
4. Run 1 (Release build): the calibration matched the paper, but the filters did not: env1 A `Position RMSE: 0.726073` (filter log of run 1) and AH `Position RMSE: -nan`. The demo crashed on the NaN (parser fixed afterwards).
5. Diagnosis. Rebuilt with `-O0`: A 0.175343 and C 0.0970597, the paper's values. Rebuilt with `-O1 -fsanitize=address`: `AddressSanitizer: stack-use-after-scope` in `inrol::get_Sigmma1` (`filter_math_utility.cpp:60`, called from `kalman_filter.cpp:366` get_error_Phi). Cause: `auto term2 = -Thth / (nw * nw) * (get_Sigmma0(...) - ...)` keeps a reference to the temporary returned by `get_Sigmma0`. The same pattern appears in get_Sigmma1/2/3, and `auto J_of_distance_wrt_p = J_of_norm(ray) * ...` in `kalman_filter.cpp:344-345` is similar. `docker/fix_eigen_auto.sh` rewrites these to `Matrix3d` / `Eigen::Matrix<double, 1, 3>` before compiling. With the fix, the ASan build runs clean for all five filters and gives A 0.175343, AH 0.154132, B 0.136534, BH 0.121306, C 0.0970597 on Env. #1.
6. Rebuilt the demo image with the fix. Run 2 (default command, temporary output) and run 3 (`OUT_DIR` mounted) both print `[demo] RESULT: PASS`, with identical numbers (diff of the two logs is empty). After the last edit to `docker/`, the final image was rebuilt and run 4 (default command) printed the same lines again. Each run takes about 3.5 min on 3 CPUs; the three model calibrations take most of that.
7. Stretch, Table II. `docker/Dockerfile.anchor_calib` (FROM the demo image) adds the Ubuntu `colmap` 3.9.1 package (no CUDA), the vocabulary tree from demuc.de (still online, 117893693 bytes) and the two image sets. `docker/run_anchor_calibration.py` runs `create_colmap_prj.py` and the four COLMAP commands, then the C++ chain and the anchor RMSE (same formula as `plot_anchor_poses.py`).
   - First run: `Failed to parse options unrecognised option 'SiftMatching.multiple_models'`. COLMAP 3.9 moved the two-view geometry options to `TwoViewGeometry.*`. The driver now moves those six options to a `[TwoViewGeometry]` section with the authors' values. It drops only `Mapper.ba_global_use_pba` / `ba_global_pba_gpu_index`, which are unknown to 3.9 and were off anyway. It also sets `use_gpu=false` and 3 threads (the authors' configs ask for SiftGPU).
   - Second run, Env. #1: feature extraction 15:06-15:07 and sequential matching (with loop detection) until 15:16. `colmap mapper` was still running at 15:51 (35 min, ~290 % CPU per `docker stats`) and had written no model to `output/`. I stopped the container (`docker stop`) to stay near the time box. No anchor self-calibration result was obtained.

## Result

Run 3 (identical to run 2):

```
[demo] env1 filter A  position RMSE 17.5 cm
[demo] env1 filter AH position RMSE 15.4 cm
[demo] env1 filter B  position RMSE 13.7 cm
[demo] env1 filter BH position RMSE 12.1 cm
[demo] env1 filter C  position RMSE 9.7 cm
[demo] env2 filter A  position RMSE 22.1 cm
[demo] env2 filter AH position RMSE 20.9 cm
[demo] env2 filter B  position RMSE 17.3 cm
[demo] env2 filter BH position RMSE 15.0 cm
[demo] env2 filter C  position RMSE 13.8 cm

[demo] Table I (test dataset, 22536 ranges)
[demo]   model  sigma(ours/paper)  gamma(ours/paper)  RMSE cm (ours/paper)
[demo]   A      0.154 / 0.153      - / -        15.5 / 15.5
[demo]   B      0.127 / 0.127      - / -        13.3 / 13.3
[demo]   C      0.090 / 0.090      0.048 / 0.048        13.3 / 13.3
...
[demo]   env2 C  ours  13.8  paper  13.1  diff  +0.7 ok
[demo]   env2 best filter: C

[demo] RESULT: PASS (env1 C 9.7 cm (paper 9.7), A-EKF 17.5 (paper 17.5); env2 C 13.8 cm (paper 13.1), A-EKF 22.1 (paper 22.2))
```

| Quantity (paper source) | Paper | Ours |
| --- | --- | --- |
| Table I sigma A / B / C | 0.153 / 0.127 / 0.090 | 0.1538 / 0.1275 / 0.0903 |
| Table I gamma C | 0.048 | 0.0477 |
| Table I range RMSE A / B / C (test set) | 15.5 / 13.3 / 13.3 cm | 15.5 / 13.3 / 13.3 cm |
| Table III Env.1 A-EKF / A-Huber / B-EKF / B-Huber / C | 17.5 / 15.4 / 13.7 / 12.1 / 9.7 cm | 17.5 / 15.4 / 13.7 / 12.1 / 9.7 cm |
| Table III Env.2 A-EKF / A-Huber / B-EKF / B-Huber / C | 22.2 / 20.9 / 17.3 / 15.0 / 13.1 cm | 22.1 / 20.9 / 17.3 / 15.0 / 13.8 cm |
| Table II anchor self-calibration | A 14.9/15.9 cm, B 9.2/9.2 cm, C 8.7/8.4 cm | not obtained (COLMAP mapper not finished on CPU) |

Reduction of the proposed filter vs the standard EKF (model A): Env.1 44.6 %, Env.2 37.6 %. The paper says "40% to 45%".

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/INRoL__inrol_uwb_localization.git
cd INRoL__inrol_uwb_localization
docker build --progress=plain -t osrr/inrol__inrol_uwb_localization:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/inrol__inrol_uwb_localization:demo
# keep the outputs (estimated trajectories, calibration results, histogram PNG):
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v "$PWD/out:/out" -e OUT_DIR=/out osrr/inrol__inrol_uwb_localization:demo

# optional: anchor self-calibration with COLMAP (Table II), CPU only, slow
docker build --progress=plain -f docker/Dockerfile.anchor_calib -t osrr/inrol__inrol_uwb_localization:anchor_calib .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e ENVS="1" -e MODELS="A B C" osrr/inrol__inrol_uwb_localization:anchor_calib
```

All data is in the repository. The anchor stage downloads the COLMAP vocabulary tree (118 MB, demuc.de) at build time.

## Limitations / notes

- Table III "calibrated" columns (filter with self-calibrated anchors) were not run: upstream hard-codes `use_calibrated_anchor = false`, and enabling it would mean editing upstream code.
- Env.2 proposed filter: 13.8 cm vs 13.1 cm in the paper. Every other filter number matches to within 0.1 cm. Does the paper's Env.2 C number come from a different calibration run or code version? Not confirmed.
- The Eigen `auto` bug is in upstream code, and the results depend on compiler and optimisation level. Did the authors' compiler happen to evaluate the expressions before the temporaries died? Not confirmed. The fix in `docker/fix_eigen_auto.sh` is a candidate upstream fix.
- `CMakeLists.txt` forces `CMAKE_BUILD_TYPE "Release"` and uses no `-march=native`.
- The container user `demo` has UID 1001 (Ubuntu 24.04 already has `ubuntu` at 1000). Files written to a mounted folder belong to that UID on the host.
- Model calibration was not checked with ASan, but its results match Table I to three decimals.
- Table II (anchor self-calibration, the paper's second contribution) is not reproduced. The pipeline is containerised and gets through COLMAP feature extraction and matching. The CPU mapper on 578 images with up to 8192 SIFT features per image did not finish in 35 min. A GPU COLMAP build or more time would be the next step.
- The headline result is therefore Tables I and III (model calibration and filtering) on the authors' data. Those match the paper (demo PASS against the criterion fixed in advance). The result is `partial` rather than `success` only because one of the paper's three experiments (Table II, plus the "calibrated" columns of Table III, which depend on it) was not reproduced.

## Reviewer note (2026-12-19)
Checked against the run log and the paper.

- **Table III, ground-truth anchors:** Env1 A/AH/B/BH/C gives 17.5/15.4/13.7/12.1/9.7 cm, as in the paper. Env2 gives 22.1/20.9/17.3/15.0/13.8 cm against the paper's 22.2/…/13.1.
- **Result line:** `[demo] RESULT: PASS (env1 C 9.7 cm (paper 9.7), A-EKF 17.5 (paper 17.5); env2 C 13.8 cm (paper 13.1), A-EKF 22.1 (paper 22.2))`.
- **Why partial is kept:** Table II (anchor self-calibration with COLMAP) and the calibrated columns of Table III were not obtained. The CPU COLMAP mapper did not finish in 35 min.
- **Eigen `auto`-temporary bug:** at -O3 it diverges the filter. The fix applies to the image's copy of the sources only, and the ASan evidence is described in Steps.

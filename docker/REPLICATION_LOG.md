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
replication_files: Dockerfile, docker/run_demo.py, docker/eval_model_test.py, docker/fix_eigen_auto.sh, docker/Dockerfile.anchor_calib, docker/Dockerfile.anchor_calib_gpu, docker/run_anchor_calibration.py
base_image: ubuntu:24.04
gpu_required: optional
data: bundled (example/ parsed UWB/IMU/mocap text files; 578 + 582 images for anchor self-calibration); COLMAP vocabulary tree downloaded (118 MB, demuc.de)
demo: calibrates UWB range models A/B/C on the bundled calibration set, evaluates them on the test set (Table I) and runs the five Kalman filters on Env.1 and Env.2 with ground-truth anchors (Table III); a second image runs COLMAP with GPU SIFT, the anchor self-calibration (Table II) and the filters with self-calibrated anchors (Table III calibrated)
run_command: docker build --progress=plain -t osrr/inrol__inrol_uwb_localization:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/inrol__inrol_uwb_localization:demo
result: partial
result_detail: "bundled data. Table I sigma 0.154/0.127/0.090, gamma 0.048, test RMSE 15.5/13.3/13.3 cm (paper identical). Table III GT anchors Env1 A/AH/B/BH/C 17.5/15.4/13.7/12.1/9.7 cm (paper identical), Env2 22.1/20.9/17.3/15.0/13.8 (paper 22.2/20.9/17.3/15.0/13.1); demo PASS, 3 identical runs. Rerun 2026-12-20 with CUDA COLMAP 3.9.1, one run per environment: Table II anchor position RMSE A/B/C Env1 14.9/13.8/11.0 cm (paper 14.9/9.2/8.7), Env2 15.5/8.1/8.4 (paper 15.9/9.2/8.4), PASS (C within 3.0 cm and below A); Table III calibrated anchors Env1 16.9/15.7/14.1/12.4/11.3 cm (paper 16.9/15.7/14.2/12.4/10.7), Env2 20.0/18.4/17.4/15.3/13.8 (paper 19.9/18.5/17.3/15.3/13.6), PASS"
fixes: Ubuntu 24.04 for Ceres >= 2.1 (ceres::Manifold; 22.04 has 2.0); undeclared NLopt header (libnlopt-cxx-dev); build-time fix of dangling Eigen expression templates in the filter (auto of temporaries, ASan stack-use-after-scope) that made the Release build diverge (A 72.6 cm, AH NaN); headless evaluator for Table I (upstream script only plots); COLMAP 3.9 option renames (SiftMatching.* -> TwoViewGeometry.*, PBA options dropped) and CPU SIFT for the optional anchor stage; rerun 2026-12-20 - COLMAP 3.9.1 built from source with CUDA (GLEW/OpenGL needed at configure time, <memory> force-included for GCC 13, fixed CUDA architectures); filter with self-calibrated anchors built from a build-time copy of filtering_state_estimation.cpp with use_calibrated_anchor flipped (upstream file untouched); COLMAP and chain split in two stages so only COLMAP uses the GPU; three batch optimisations side by side
image_size: 1.0 GB (demo), 1.87 GB (anchor_calib_gpu)
build_minutes: 3 (demo), 16 (anchor_calib_gpu, 8 of them base image download)
work_minutes: 120 (2026-12-19) + 180 (rerun 2026-12-20)
date: "2026-12-19"
---

## Summary

**Update 2026-12-20:** the rerun proposed `success`; the reviewer kept `partial` (see the reviewer note at the end). The rerun at the end of this log ("Rerun (2026-12-20)") completed Table II and the calibrated columns of Table III with a CUDA build of COLMAP. The text from here to that section describes the earlier run of 2026-12-19 and is kept as written.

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
- **To try with a GPU:** rerun the anchor stage with SiftGPU/CUDA COLMAP, which could complete the result (done in the rerun below).
- **Eigen `auto`-temporary bug:** at -O3 it diverges the filter. The fix applies to the image's copy of the sources only, and the ASan evidence is described in Steps.

## Rerun (2026-12-20)

Rerun by Claude Fable 5.2 to complete Table II and the "calibrated" columns of Table III with a CUDA build of COLMAP. The text above this heading is the earlier run and is kept as written, apart from the front matter and one update line at the top of the Summary.

### Pass criteria (written 2026-12-20 14:15 CET, before the first measured run of this rerun)

The Table I / Table III ground-truth criterion of step 0 is unchanged. The two new experiments are judged as follows:

- **Table II (anchor self-calibration).** Unchanged from the stretch target of step 0, now required for both environments: PASS if, in Env. #1 AND Env. #2, the model C anchor position RMSE is within ±3.0 cm of the paper (Env.1 8.7 cm, Env.2 8.4 cm) AND lower than model A's in the same environment (paper A 14.9 / 15.9 cm). Reported but not part of PASS: model A and B position RMSE (paper A 14.9 / 15.9 cm, B 9.2 / 9.2 cm) and orientation RMSE (paper B 30.3 / 29.5 deg, C 30.4 / 38.9 deg).
- **Table III, "calibrated" columns** (filter run with the self-calibrated anchors of the same model: A and A-Huber with model A anchors, B and B-Huber with model B anchors, C with model C anchors, as `filtering_state_estimation.cpp:28-56` selects them). PASS if, in Env. #1 AND Env. #2, all five filters give a position RMSE within ±2.0 cm of the paper's calibrated value (Env.1: 16.9/15.7/14.2/12.4/10.7 cm; Env.2: 19.9/18.5/17.3/15.3/13.6 cm) AND model C is the lowest of the five in each environment. Same tolerance and form as the ground-truth criterion.
- The result is upgraded to `success` only if both new criteria pass (and the unchanged Table I / III demo still prints PASS). A FAIL is reported as FAIL with the numbers; neither tolerance will be changed after a run.
- COLMAP is not deterministic across builds and GPUs (SIFT on GPU, multi-threaded mapper), so every complete run is reported, not the best.

### What ran

1. **CUDA COLMAP image.** New `docker/Dockerfile.anchor_calib_gpu`, layered on the demo image. A build stage on `nvidia/cuda:12.6.3-devel-ubuntu24.04` compiles COLMAP **3.9.1** (tag `3.9.1`, commit e990364, the same version as the Ubuntu package of the earlier run) with `-DCUDA_ENABLED=ON -DGUI_ENABLED=OFF`, at most 3 jobs. The final stage copies the `colmap` binary plus `libcudart.so.12` and `libcurand.so.10` into the demo image. `colmap help` in the build prints `COLMAP 3.9.1 ... (Commit e990364 on 2024-01-08 with CUDA)` (build log). The official `colmap/colmap` Docker Hub image has only date tags of current COLMAP versions, so it was not used.
   - Build error 1 (first build): `Could NOT find OpenGL`. COLMAP 3.9.1 needs GLEW and OpenGL at configure time even with the GUI off. Added `libglew-dev libgl-dev` (build) and `libglew2.2 libgl1 libopengl0` (runtime).
   - Build error 2 (second build): `line.cc:63:8: error: 'unique_ptr' is not a member of 'std'` with GCC 13. Fixed with `-DCMAKE_CXX_FLAGS="-include memory -include cstdint"`.
   - `-DCMAKE_CUDA_ARCHITECTURES="61;75;86"`: the default `native` needs a GPU during `docker build`.
   - The COLMAP compile step took 6.0 min (step 11, 357 s). The base image download (about 4 GB) took 8 min on this network.
2. **GPU bundle adjustment: not available.** COLMAP 3.9.1 has no GPU bundle adjustment (`Mapper.ba_use_gpu` came in later versions and needs a Ceres build with CUDA), and its `ba_global_use_pba` option of the authors' config no longer exists. So GPU is used for SIFT extraction and matching only, and the mapper runs on CPU. The mapper is where almost all the time goes (see timings).
3. **Calibrated anchors without editing upstream.** No parameter path exists: `use_calibrated_anchor` is a local `bool` (`c++/app/filtering_state_estimation.cpp:61`). The image builds a second binary, `filtering_state_estimation_calibrated`, from a build-time copy of that file made with `sed` that flips only this flag. The Dockerfile checks that the copy differs in exactly one line, and `diff` in the image shows only line 61 (`false` -> `true`). The upstream file and the upstream binary are unchanged; `git status` shows no modified tracked file. The binary then reads `<optimized_result_X>/aligned_anchor_poses.txt` of the filter's own model (A for A/A-Huber, B for B/B-Huber, C for C).
4. **Driver.** `docker/run_anchor_calibration.py` now has two stages that share `OUT_DIR`: `STAGE=colmap` (the only one run with `--gpus all`) and `STAGE=chain` (CPU, `NVIDIA_VISIBLE_DEVICES=void`). The chain stage runs the authors' five C++ steps, the Table II RMSE, and then the five filters with calibrated and with ground-truth anchors. The COLMAP configs are the authors' ones with the same changes as on 2026-12-19 (six `SiftMatching.*` options moved to `TwoViewGeometry.*` with the authors' values, two PBA options dropped, 3 threads), but now with `use_gpu=true` as the authors have it. `log_to_stderr=true` was added to see progress.
5. **Runs** (one complete run per environment, all containers `--cpus=3`):
   - 14:43: a first start of the COLMAP stage was stopped after 3 min, before the mapper had registered anything visible, because the authors' `log_to_stderr=false` leaves the logs empty. No result came from it. Restarted at 14:47 with logging on.
   - COLMAP stage, Env. #1 and Env. #2 in two containers (each `--cpus=3 --gpus all`). GPU at 44 °C or below in the samples taken (`nvidia-smi` before the start and during SIFT).
   - Chain stage, Env. #2 (15:59-16:46) and Env. #1 (16:37-17:06), each in its own CPU container. A first Env. #2 chain container (15:42) ran the three models one after another and was stopped in model A at iteration 17, because 50 iterations of 45 to 60 s each for three models would take too long. The driver now runs the three `full_batch_optimization` processes side by side (`JOBS=3`). The costs of model A in the stopped run and in the complete run are identical at the iterations both logged (iter 9: 525075, iter 12: 990164, iter 14: 524972), so the chain is repeatable for a given COLMAP model.

Timings on 3 CPUs and the RTX 3090 (from the COLMAP `Elapsed time` lines in `env*_colmap_*.log` of the output folder):

| Step | Env. #1 (578 images) | Env. #2 (582 images) | 2026-12-19, CPU |
| --- | --- | --- | --- |
| Feature extraction (GPU SIFT) | 0.22 min | 0.22 min | about 2 min |
| Sequential matching + loop detection (GPU) | 2.15 min | 2.12 min | about 9 min |
| Incremental mapper (CPU) | 106.0 min | 47.6 min | stopped at 35 min |
| Registered images / 3D points / mean reprojection error | 578 / 24479 / 0.840 px | 582 / 26721 / 0.820 px | - |
| `full_batch_optimization`, three models side by side | about 29 min | about 47 min | - |

The mapper is slow because of global bundle adjustment: near the end, one global adjustment of about 915 000 residuals takes 3.5 to 7.5 min (`env2_colmap_mapper.log`: `Time : 210.602 [s]` to `423.471 [s]`; `env1_colmap_mapper.log`: up to `452.022 [s]`), and the authors' options allow up to five refinement rounds after each 10 % of growth. Both mappers registered every image in a single model.

### Result of the rerun

Table II, anchor self-calibration (position RMSE in cm, orientation RMSE in degrees; from the chain-stage output of each environment):

| Model | Env.1 position paper / ours | Env.1 orientation paper / ours | Env.2 position paper / ours | Env.2 orientation paper / ours |
| --- | --- | --- | --- | --- |
| A | 14.9 / 14.9 | - / 30.5 | 15.9 / 15.5 | - / 3.8 |
| B | 9.2 / 13.8 | 30.3 / 42.2 | 9.2 / 8.1 | 29.5 / 29.5 |
| C | 8.7 / 11.0 | 30.4 / 44.7 | 8.4 / 8.4 | 38.9 / 41.0 |

Table III, filter position RMSE in cm with the self-calibrated anchors ("calibrated" columns), and with ground-truth anchors from the same containers for reference:

| Filter | Env.1 calibrated paper / ours | Env.1 ground truth paper / ours | Env.2 calibrated paper / ours | Env.2 ground truth paper / ours |
| --- | --- | --- | --- | --- |
| A, EKF | 16.9 / 16.9 | 17.5 / 17.5 | 19.9 / 20.0 | 22.2 / 22.1 |
| A, Huber | 15.7 / 15.7 | 15.4 / 15.4 | 18.5 / 18.4 | 20.9 / 20.9 |
| B, EKF | 14.2 / 14.1 | 13.7 / 13.7 | 17.3 / 17.4 | 17.3 / 17.3 |
| B, Huber | 12.4 / 12.4 | 12.1 / 12.1 | 15.3 / 15.3 | 15.0 / 15.0 |
| C, proposed | 10.7 / 11.3 | 9.7 / 9.7 | 13.6 / 13.8 | 13.1 / 13.8 |

Result lines:

```
[anchor_calib] TABLE II RESULT: PASS (env1 C 11.0 cm (paper 8.7))
[anchor_calib] TABLE III CALIBRATED RESULT: PASS (env1 A/AH/B/BH/C 16.9/15.7/14.1/12.4/11.3 cm)
[anchor_calib] RESULT: PASS (envs 1; Table II PASS, Table III calibrated PASS)
[anchor_calib] TABLE II RESULT: PASS (env2 C 8.4 cm (paper 8.4))
[anchor_calib] TABLE III CALIBRATED RESULT: PASS (env2 A/AH/B/BH/C 20.0/18.4/17.4/15.3/13.8 cm)
[anchor_calib] RESULT: PASS (envs 2; Table II PASS, Table III calibrated PASS)
```

Against the criteria written before the runs:

- **Table II: PASS in both environments.** Model C is at 11.0 cm in Env. #1 (paper 8.7, difference +2.3 cm, inside ±3.0) and 8.4 cm in Env. #2 (paper 8.4). Model C is below model A in both (11.0 < 14.9, 8.4 < 15.5).
- **Table III calibrated: PASS in both environments.** All ten values are within 0.6 cm of the paper (tolerance 2.0), eight of them within 0.1 cm, and model C is the best filter in both.
- The Table I / III ground-truth criterion is unchanged. The demo image was not rebuilt or rerun today (same image as run 4 of 2026-12-19, which printed PASS); the ground-truth columns computed in today's containers equal run 4 (Env.1 17.5/15.4/13.7/12.1/9.7, Env.2 22.1/20.9/17.3/15.0/13.8 cm).

So every experiment of the paper is now reproduced under the pre-set criteria, and the rerun proposed `success` (the reviewer kept `partial`, see the note at the end). Three things are weaker than the paper and are not covered by the criterion; a reviewer may weigh them differently:

- Env. #1 anchor positions are worse than the paper for the two directional models: B 13.8 cm (paper 9.2) and C 11.0 cm (paper 8.7). Model A matches (14.9 / 14.9). Is this the COLMAP version, or one COLMAP run being less accurate than the authors' one? Not confirmed: there is one run only.
- In Env. #2 our model B (8.1 cm) is slightly better than our model C (8.4 cm), while the paper has C best in both environments (9.2 vs 8.4). The paper's statement that C gives the best anchor positions is reproduced in Env. #1 only; the larger effect, B and C far better than A, is reproduced in both.
- Orientation RMSE (reported only) is 42.2 / 44.7 deg for B / C in Env. #1 against 30.3 / 30.4 in the paper, and 29.5 / 41.0 deg in Env. #2 against 29.5 / 38.9. The paper itself says the orientation is poorly observable.

The paper's remark that the filter RMSE with self-calibrated anchors "increases only by 4% to 10%" for the proposed filter: ours is +16 % in Env. #1 (9.7 -> 11.3 cm; paper 9.7 -> 10.7, +10 %) and 0 % in Env. #2 (13.8 -> 13.8; paper 13.1 -> 13.6, +4 %).

### Fixes and deviations of the rerun

- COLMAP 3.9.1 built from source with CUDA, pinned by tag. The authors' COLMAP version is not stated; their config files use option names from before 3.9 (`SiftMatching.multiple_models`, `Mapper.ba_global_use_pba`), so their version was older. Does the version change the anchor result? Not tested.
- No GPU bundle adjustment (not in COLMAP 3.9.1). SIFT extraction and matching ran on the GPU, as in the authors' config.
- The calibrated filter is a build-time copy of the upstream app with one flag flipped, as described above. Nothing else in the filter differs.
- One complete run per environment only. A second COLMAP run (2.5 h of mapper time) was not made. COLMAP with GPU SIFT and a multi-threaded mapper is not bit-repeatable, so a second run could differ in the last digit or more. The chain after COLMAP is repeatable (see the model A costs above).
- The combined result line for both environments in one container (`ENVS="1 2"`, the default) was not produced: each environment was evaluated in its own container against the same criterion.
- `docker/run_anchor_calibration.py` was edited after the measured runs in one place only: the overall `RESULT` line no longer fails when the calibrated filter binary is absent (the CPU image `Dockerfile.anchor_calib`). The final image was rebuilt with it; the numbers above come from the image before that edit.
- Correction to the text above: Env. #2 has 582 images, not 579 (`ls example/anchor_self_calibration2/parsed_dataset/img | wc -l`).
- Model A does not estimate the anchor orientation (the paper prints "-"); the value printed for A (30.5 / 3.8 deg) is the error of the orientation it was given. Is that the anchor prior of `anchor_prior*.yaml` after alignment? Not checked.
- Time: the rerun took about 180 minutes, most of it waiting for the Env. #1 mapper (106 min).
- CPU-only path: `docker/Dockerfile.anchor_calib` still exists but was never completed end to end; with the timings above it would need the same mapper time plus about 11 min for SIFT per environment.

### How to reproduce the rerun

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/INRoL__inrol_uwb_localization.git
cd INRoL__inrol_uwb_localization
docker build --progress=plain -t osrr/inrol__inrol_uwb_localization:demo .
docker build --progress=plain -f docker/Dockerfile.anchor_calib_gpu -t osrr/inrol__inrol_uwb_localization:anchor_calib_gpu .
mkdir -p out && chmod 777 out
# 1) COLMAP with GPU SIFT (about 50 to 110 min per environment on 3 CPUs, almost all in the CPU mapper)
docker run --rm --cpus=3 --gpus all -v "$PWD/out:/out" -e OUT_DIR=/out -e STAGE=colmap osrr/inrol__inrol_uwb_localization:anchor_calib_gpu
# 2) anchor self-calibration (Table II) and filters with calibrated anchors (Table III), CPU only, about 45 min per environment
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v "$PWD/out:/out" -e OUT_DIR=/out -e STAGE=chain osrr/inrol__inrol_uwb_localization:anchor_calib_gpu
```

Add `-e ENVS=1` or `-e ENVS=2` to run one environment. The image needs an NVIDIA GPU of the Pascal generation or newer for stage 1.

## Reviewer note (2026-12-20)

Checked: the criteria section is dated 14:15 and the first measured COLMAP output is 14:47; the chain-stage logs of both environments print `TABLE II RESULT: PASS` and `TABLE III CALIBRATED RESULT: PASS` with the numbers above. The Table III calibrated columns match the paper closely in both environments, and Table II model A matches.

The result is kept at `partial`, not `success`:
- The Table II criterion only tests model C. Model B in Env. #1 is 13.8 cm against the paper's 9.2 cm (+50 %), outside any tolerance comparable to the one used for C.
- The paper's finding that model C gives the best anchor positions holds in Env. #1 only; in Env. #2 our B (8.1 cm) beats C (8.4 cm).
- One COLMAP run per environment, and COLMAP is not bit-repeatable, so the Table II numbers have no repeat.

Also noted: the driver was edited by one line after the measured runs (fallback when the calibrated binary is absent) and the chain was not rerun on the final image.

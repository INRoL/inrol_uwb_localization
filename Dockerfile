# Headless replication image for INRoL/inrol_uwb_localization
# (T. Kim, B. Yoon, D. J. Lee, "UWB-Based Localization System Considering
#  Antenna Anisotropy and NLOS/Multipath Conditions", IROS 2024).
#
# Build (at most 3 parallel jobs):
#   docker build --progress=plain -t osrr/inrol__inrol_uwb_localization:demo .
#
# Run the default demo (CPU only, no GPU needed, no display):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#     --name osrr_inrol_uwb osrr/inrol__inrol_uwb_localization:demo
#
# The demo calibrates the three UWB range measurement models (A, B, C) on the
# bundled calibration dataset, evaluates them on the bundled test dataset
# (paper Table I) and runs the five Kalman filter variants (A/AH/B/BH/C) on the
# bundled Env. #1 and Env. #2 filtering datasets with ground-truth anchors
# (paper Table III, "ground truth" columns). It ends with
#   [demo] RESULT: PASS|FAIL
# Outputs go to $OUT_DIR (default: a fresh temporary directory); mount a host
# folder there to keep them, e.g. -v "$PWD/out:/out" -e OUT_DIR=/out.
# Ubuntu 24.04: the code needs Ceres >= 2.1 (ceres::Manifold); 22.04 ships 2.0.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config \
        libeigen3-dev libceres-dev libyaml-cpp-dev \
        libgoogle-glog-dev libgflags-dev \
        libnlopt-cxx-dev \
        python3 python3-pip python3-numpy python3-scipy \
        python3-matplotlib python3-yaml \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir --break-system-packages pyquaternion==0.9.9

WORKDIR /opt/inrol_uwb_localization
COPY c++ c++
COPY python python
COPY script script
COPY example/config example/config
COPY example/model_calibration example/model_calibration
COPY example/model_test example/model_test
COPY example/filtering_state_estimation1 example/filtering_state_estimation1
COPY example/filtering_state_estimation2 example/filtering_state_estimation2
COPY docker docker

# calibration.hpp includes <nlopt.hpp> (undeclared dependency, header only).
# docker/fix_eigen_auto.sh fixes dangling Eigen expression templates in the
# filter (stack-use-after-scope; without it the Release build diverges).
RUN sh docker/fix_eigen_auto.sh c++ \
    && cmake -S c++ -B c++/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build c++/build -j3

ENV MPLBACKEND=Agg \
    INROL_ROOT=/opt/inrol_uwb_localization
RUN useradd -m demo
USER demo
CMD ["python3", "/opt/inrol_uwb_localization/docker/run_demo.py"]

#!/bin/sh
# Build-time fix applied to the copy of the sources inside the image (the
# upstream files in the repository are not modified).
#
# Several Eigen expressions are stored in `auto` variables. Eigen expression
# templates keep references to their operands, so when an operand is a
# temporary (e.g. the Matrix3d returned by get_Sigmma0()) the reference dangles
# once the statement ends. AddressSanitizer reports stack-use-after-scope in
# get_Sigmma1() (filter_math_utility.cpp:56-60). With GCC 13 -O3 the Kalman
# filter then diverges (position RMSE 72.6 cm for model A, NaN for AH); built
# with -O0 the same code gives the paper's 17.5 cm. Storing the results in
# concrete matrix types evaluates them immediately and removes the bug.
set -eu
SRC="${1:-c++}"
sed -i 's/auto term\([12]\) =/Matrix3d term\1 =/' \
    "$SRC/libinroluwb/filter/filter_math_utility.cpp"
sed -i 's/auto J_of_distance_wrt_\(p\|dth\) =/Eigen::Matrix<double, 1, 3> J_of_distance_wrt_\1 =/' \
    "$SRC/libinroluwb/filter/kalman_filter.cpp"
grep -c "Matrix3d term[12] =" "$SRC/libinroluwb/filter/filter_math_utility.cpp"
grep -c "Eigen::Matrix<double, 1, 3> J_of_distance_wrt_" "$SRC/libinroluwb/filter/kalman_filter.cpp"

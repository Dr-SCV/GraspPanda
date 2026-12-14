#!/usr/bin/env bash
# The quick start in one command: download the released weights of EconomicGrasp, verify
# their SHA-256, convert them and predict grasps on the example scene.
#
# Usage: bash docker/quickstart.sh [OUT] [options of `grasppanda demo`]
#
# OUT (default: work_dirs/quickstart) receives grasps.npy, grasps.png, grasps.gif and
# example/, and the weights in OUT/weights/. A download with the right SHA-256 is kept and
# not downloaded again.
#
# The weights are released by the authors of EconomicGrasp (repository under the MIT
# license) and are trained on GraspNet-1Billion (CC BY-NC-SA 4.0, non-commercial use).
# URL and SHA-256 are those of configs/economicgrasp/metafile.yaml.
set -euo pipefail

URL=https://github.com/iSEE-Laboratory/EconomicGrasp/releases/download/v1/economicgrasp_realsense.tar
SHA256=33c99bf43d599bd259c53c090badd83771ca34b8bebdb4a27a9a45a80df32223
CONFIG=economicgrasp/economicgrasp_sunet14_g1b-realsense_10e

out="$(realpath -m "${1:-work_dirs/quickstart}")"
shift || true
# tools/convert_checkpoint.py runs from the root of the repository.
cd "$(dirname "$(realpath "$0")")/.."

mkdir -p "$out/weights"
download="$out/weights/economicgrasp_realsense.tar"
weights="$out/weights/economicgrasp_realsense.pth"

if ! echo "$SHA256  $download" | sha256sum --check --status 2>/dev/null; then
    curl --fail --location --retry 3 --output "$download" "$URL"
    echo "$SHA256  $download" | sha256sum --check
fi
python -m tools.convert_checkpoint "$download" "$weights" \
    --source-format economicgrasp --camera realsense
grasppanda demo "$CONFIG" --weights "$weights" --example --collision-filter --out "$out" "$@"

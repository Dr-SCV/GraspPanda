#!/usr/bin/env bash
# FineGrasp (arXiv 2025)
#
# Runs dataset, network and grasp decoding of the official implementation (robo_orchard_lab,
# projects/finegrasp_graspnet1b) with the released RealSense weights on the RealSense test split
# of GraspNet-1Billion (scenes 100-189, 256 frames each), collision filter off and on, and
# scores the predictions with the GraspPanda evaluator.
# The dataset loader reads one normal map per frame. The maps are not released. The normals
# stage computes them from the depth images (make_normals.py).
#
# Stages:
#   code            clone HorizonRobotics/robo_orchard_lab at 221ec0e and
#                   mahaoxiang822/Scale-Balanced-Grasp at 995d6f8, whose pointnet2 sources the
#                   README of the project uses
#   env             create the conda environment repro-finegrasp as a clone of
#                   repro-economicgrasp (Python 3.10, PyTorch 2.5.1+cu121, MinkowskiEngine,
#                   pointnet2, knn) and install the packages of the project. Without
#                   repro-economicgrasp, the code and env stages of ../economicgrasp/run.sh run
#                   first. They need a CUDA 12.x toolkit in CUDA_HOME.
#   weights         download model.safetensors and model.config.json from
#                   HorizonRobotics/FineGrasp on Hugging Face and verify their SHA-256
#   normals         write the normal maps of the test split (CPU, 64 GB of disk)
#   infer [SCENES]  predict the scenes, for example 100-129, or all (GPU). Finished frames are
#                   skipped.
#   score           run python -m tools.compare_with_official on the three test splits, collision
#                   filter off and on (CPU). Requires GraspPanda in the active environment
#                   (pip install -e .).
#   all             code, env, weights, normals, infer, score
#
# Data: GraspNet-1Billion (https://graspnet.net/datasets.html) in $GRASPPANDA_DATA/graspnet1b.
#   normals and infer read scenes/ (RealSense images of scenes 100-189). score reads models/ and
#   dex_models/.
#
# Time (one RTX 3090): normals 0.6 h with 8 workers, infer 1.2 h with three processes of 30
#   scenes each on one GPU, score about 2 min per split and filter setting with 8 workers.
# GPU memory: 1.4 GB per process (infer).
#
# Options:
#   GRASPPANDA_GRASPNET1B_ROOT  GraspNet-1Billion folder                default: $GRASPPANDA_DATA/graspnet1b
#   NORMAL_WORKERS              processes of the normals stage          default: 8
#   SCORE_WORKERS               processes of the score stage            default: 8
#   The variables of reproductions/common.sh and, for the env stage, of
#   ../economicgrasp/run.sh apply.
#
# Usage: bash run.sh [help|check|code|env|weights|normals|infer [SCENES]|score|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../common.sh"
repro_init finegrasp "$@"
STAGES=(code env weights normals infer score)
C=$WORK/code
SBG=$WORK/scale-balanced-grasp
P=$WORK/weights/finegrasp_pipeline
G1B=$(realpath -m "${GRASPPANDA_GRASPNET1B_ROOT:-$DATA_ROOT/graspnet1b}")
HF=https://huggingface.co/HorizonRobotics/FineGrasp/resolve/main/finegrasp_pipeline
NEEDS=(
  "$G1B/scenes/scene_0189/realsense|GraspNet-1Billion test scenes, https://graspnet.net/datasets.html"
  "$G1B/models|GraspNet-1Billion object models (score stage)"
  "$G1B/dex_models|GraspNet-1Billion dex_models (score stage)"
)
NEED_GRASPPANDA=1   # check reports whether the active Python environment imports grasppanda
repro_common_stages

need_grasppanda() {
  (cd "$REPO_ROOT" && python -c "import grasppanda") 2>/dev/null || {
    echo "$STAGE: the score stage requires GraspPanda in the active environment" \
      "(pip install -e . from the repository root)" >&2
    exit 1
  }
}
if [ "$STAGE" = all ]; then need_grasppanda; fi

activate() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$(repro_env finegrasp)"
}

clone_at() { # clone_at <url> <folder> <commit>
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" reset -q --hard "$3"
}

do_code() {
  clone_at https://github.com/HorizonRobotics/robo_orchard_lab.git "$C" 221ec0e
  clone_at https://github.com/mahaoxiang822/Scale-Balanced-Grasp.git "$SBG" 995d6f8
  # The build of the package writes this file. The scripts import the package from the clone.
  printf '__version__ = "%s"\n__full_version__ = "%s+221ec0e"\n__git_hash__ = "221ec0e"\n' \
    "$(cat "$C/VERSION")" "$(cat "$C/VERSION")" >"$C/robo_orchard_lab/version.py"
}

do_env() {
  local stage
  [ -f "$C/robo_orchard_lab/version.py" ] && [ -d "$SBG/pointnet2" ] || {
    echo "run the code stage first" >&2
    exit 1
  }
  if ! conda env list | grep -q "^$(repro_env economicgrasp) "; then
    for stage in code env; do bash "$HERE/../economicgrasp/run.sh" "$stage"; done
  fi
  conda env list | grep -q "^$(repro_env finegrasp) " ||
    conda create -y -n "$(repro_env finegrasp)" --clone "$(repro_env economicgrasp)"
  activate
  pip install numpy==1.23.4 pydantic==2.10.6 pydantic-settings==2.15.0 transformers==4.49.0 \
    accelerate==1.15.0 datasets==5.0.1 safetensors==0.8.0 torch-geometric==2.8.1 \
    torchmetrics==1.9.0 pyzstd==0.16.2 Deprecated==1.3.1 gymnasium==1.4.0 ordered-set==4.1.0 \
    rtoml==0.14.0 timeout-decorator==0.5.0 duckdb==1.5.6 duckdb_engine==0.17.0 \
    SQLAlchemy==2.0.59 sortedcontainers==2.4.0 pccm==0.4.16 ccimport==0.4.4 fire==0.7.1 \
    portalocker==4.5.0 lark==1.3.1 einops==0.8.2
  # Without dependencies: numpydantic declares NumPy 2 and spconv declares cumm < 0.8. Both
  # run with the versions of this environment.
  pip install --no-deps robo_orchard_core==0.4.0 numpydantic==1.10.0 spconv-cu121==2.3.8 \
    cumm-cu121==0.8.2
  PYTHONPATH=$HERE:$C:$SBG:$SBG/pointnet2 python -c \
    "import predict; predict.install_knn(); import robo_orchard_lab.models.finegrasp"
}

do_weights() {
  repro_fetch "$HF/model.safetensors" "$P/model.safetensors" \
    30c1f335567dcd726c11fb60249da65e26cc92c2f82928a4e4123ac235b38f79
  repro_fetch "$HF/model.config.json" "$P/model.config.json" \
    a152d95fa0b255fb6edd414a8876f22847b2053d04c1995ced31bd65507adf9d
}

do_normals() {
  activate
  OMP_NUM_THREADS=1 python "$HERE/make_normals.py" "$G1B" "$WORK/data" --workers "${NORMAL_WORKERS:-8}"
}

do_infer() {
  activate
  OMP_NUM_THREADS=2 python "$HERE/predict.py" --code "$C" --sbg "$SBG" --pipeline "$P" \
    --data "$WORK/data" --out "$WORK/out/dump" --scenes "$1"
}

do_score() {
  need_grasppanda
  cd "$REPO_ROOT"
  local variant split
  for variant in raw cd; do
    for split in test_seen test_similar test_novel; do
      GRASPPANDA_GRASPNET1B_ROOT="$G1B" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
        python -m tools.compare_with_official --predictions "$WORK/out/dump/$variant" \
        --camera realsense --split "$split" --workers "${SCORE_WORKERS:-8}" \
        --out "$WORK/out/score_${variant}_$split.npy"
    done
  done
}

# Each stage runs in a subshell with its own conda environment.
if repro_stage code; then (do_code); fi
if repro_stage env; then (do_env); fi
if repro_stage weights; then (do_weights); fi
if repro_stage normals; then (do_normals); fi
if repro_stage infer; then
  if [ "$STAGE" = infer ]; then (do_infer "${2:-100-189}"); else (do_infer 100-189); fi
fi
if repro_stage score; then (do_score); fi

"""Predictions of the official FineGrasp implementation in the graspnetAPI layout.

    python predict.py --code DIR --sbg DIR --pipeline DIR --data DIR --out DIR [--scenes 100-189]

Dataset, network, grasp decoding and collision filter are those of robo_orchard_lab. The
repository evaluates accelerate checkpoints only (``train.py --eval_only``), so this script
loads the released ``model.safetensors`` into the model of the project configuration. It also
provides ``robo_orchard_lab.ops.knn.knn_modules``, which the code imports and the repository
does not contain: the wrapper of the ``knn_pytorch`` extension.

OUT receives two sets of files: ``raw`` with the collision filter off (``collision_thresh`` of
the configuration, -1) and ``cd`` with the filter on (0.01, the value in the comment of the
configuration). Finished frames are skipped.
"""

import argparse
import importlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

VARIANTS = {"raw": -1, "cd": 0.01}
CONFIG = "projects/finegrasp_graspnet1b/configs/config_finegrasp_minkunet.py"


def install_knn() -> None:
    try:
        extension = importlib.import_module("knn_pytorch.knn_pytorch")
    except ImportError:
        extension = importlib.import_module("knn_pytorch")

    def knn(ref, query, k=1):
        found = torch.empty(query.shape[0], k, query.shape[2]).long().to(ref.device)
        extension.knn(ref.float(), query.float().to(ref.device), found)
        return found

    import robo_orchard_lab.ops as ops

    package = types.ModuleType("robo_orchard_lab.ops.knn")
    package.__path__ = []
    module = types.ModuleType("robo_orchard_lab.ops.knn.knn_modules")
    module.knn = knn
    package.knn_modules = module
    ops.knn = package
    sys.modules[package.__name__] = package
    sys.modules[module.__name__] = module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--code", type=Path, required=True, help="clone of robo_orchard_lab")
    parser.add_argument("--sbg", type=Path, required=True, help="clone of Scale-Balanced-Grasp")
    parser.add_argument("--pipeline", type=Path, required=True, help="folder of model.safetensors")
    parser.add_argument("--data", type=Path, required=True, help="output of make_normals.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", default="100-189", metavar="A-B")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    # Python sources of pointnet2, which the README of the project takes from this repository.
    sys.path += [str(args.sbg.resolve()), str(args.sbg.resolve() / "pointnet2")]

    install_knn()
    from robo_orchard_lab.dataset.collates import collate_batch_dict
    from robo_orchard_lab.utils import seed_everything
    from safetensors.torch import load_file

    seed_everything(2025)  # the seed of train.py
    spec = importlib.util.spec_from_file_location("finegrasp_config", args.code / CONFIG)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    settings = config.get_trainer_cfg().model_copy(
        update={"data_root": str(args.data.resolve()), "eval_batch_size": args.batch_size}
    )
    model_config, model = config.build_model()
    for key, value in json.loads((args.pipeline / "model.config.json").read_text()).items():
        if key not in ("__config_type__", "class_type", "loss"):
            assert getattr(model_config, key) == value, (key, value)
    model.load_state_dict(load_file(args.pipeline / "model.safetensors"), strict=True)
    model.cuda().eval()

    dataset = config.build_dataset(settings)[3].dataset
    assert len(dataset) == 90 * 256
    first, last = map(int, args.scenes.split("-"))

    def done(index: int) -> bool:
        name = f"{dataset.scenename[index]}/realsense/{index % 256:04d}.npy"
        return all((args.out / variant / name).exists() for variant in VARIANTS)

    todo = [i for i in range((first - 100) * 256, (last - 99) * 256) if not done(i)]
    print(f"{len(todo)} frames", flush=True)
    loader = DataLoader(
        Subset(dataset, todo),
        batch_size=args.batch_size,
        num_workers=4,
        collate_fn=collate_batch_dict,
    )
    metrics = []
    for variant, threshold in VARIANTS.items():
        metric = config.build_metric(model_config, settings, str(args.out.resolve() / variant))[1]
        assert metric.voxel_size_cd == 0.01 and metric.collision_thresh == -1
        metric.collision_thresh = threshold
        metrics.append(metric)

    start = time.time()
    for step, batch in enumerate(loader):
        inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.no_grad():
            predicted = model(inputs)
            for metric in metrics:
                metric.update(batch, predicted)
        del inputs, predicted
        torch.cuda.empty_cache()  # MinkowskiEngine allocates outside the pool of PyTorch
        if step % 50 == 0:
            count = min((step + 1) * args.batch_size, len(todo))
            print(f"{count}/{len(todo)} frames, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()

"""Run the first rounds of GIGA's clutter removal benchmark and log every state.

    cd GIGA && PYTHONPATH=src python log_clutter.py --model giga_pile.pt --scene pile --out DIR

Run it inside a clone of https://github.com/UT-Austin-RPL/GIGA, in the environment of that
repository. Simulator, planner and settings are those of its ``sim_grasp_multiple.py --num-view 1
--sideview --add-noise dex --force --best``. One ``.npz`` is written for every attempt: the
objects before the grasp and after the lift, the links of the hand, and all grasps that the
network proposed with their scores.
"""

import argparse
from pathlib import Path

import numpy as np
from vgn.detection_implicit import VGNImplicit
from vgn.experiments import clutter_removal
from vgn.simulation import ClutterRemovalSim
from vgn.utils.misc import set_random_seed

STATE = {}


def snapshot(world):
    """Visual shapes of every body: mesh file, scale, pose of the shape."""
    p, out = world.p, []
    for uid, body in world.bodies.items():
        for shape in p.getVisualShapeData(uid):
            link, scale, file, at, turn = shape[1], shape[3], shape[4], shape[5], shape[6]
            if link < 0:
                # The base pose is that of the center of mass, the visual frame that of the link.
                mass = p.invertTransform(*p.getDynamicsInfo(uid, -1)[3:5])
                base = p.multiplyTransforms(*p.getBasePositionAndOrientation(uid), *mass)
            else:
                base = p.getLinkState(uid, link, computeForwardKinematics=True)[4:6]
            at, turn = p.multiplyTransforms(*base, at, turn)
            name = file.decode() if isinstance(file, bytes) else file
            out.append((uid, body.name, link, name, *scale, *at, *turn))
    return out


class LoggedSim(ClutterRemovalSim):
    def execute_grasp(self, grasp, remove=True, allow_contact=False):
        STATE["before"] = snapshot(self.world)
        check = self.check_success

        def checked(gripper):
            STATE["after"] = snapshot(self.world)
            STATE["opening"] = gripper.read()
            return check(gripper)

        self.check_success = checked
        STATE.pop("after", None)
        result = super().execute_grasp(grasp, remove, allow_contact)
        self.check_success = check
        folder, number = STATE["out"], STATE["count"]
        STATE["count"] += 1
        pack = {"label": int(result[0]), "opening": STATE.get("opening", 0.0)}
        for key in ("before", "after"):
            if key in STATE:
                pack[key] = np.array([repr(row) for row in STATE[key]])
        pack["grasps"] = np.array(
            [[*g.pose.rotation.as_quat(), *g.pose.translation, g.width] for g in STATE["grasps"]]
        )
        pack["scores"] = np.asarray(STATE["scores"])
        pack["round"] = STATE["round"]
        np.savez(folder / f"{number:04d}.npz", **pack)
        return result

    def reset(self, count):
        STATE["round"] += 1
        super().reset(count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--scene", choices=["pile", "packed"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    STATE.update(out=a.out, count=0, round=-1)
    planner = VGNImplicit(
        a.model, "giga", best=True, qual_th=0.9, force_detection=True, out_th=0.1, select_top=False
    )

    def plan(state):
        grasps, scores, seconds = planner(state)
        STATE["grasps"], STATE["scores"] = grasps, scores
        return grasps, scores, seconds

    clutter_removal.ClutterRemovalSim = LoggedSim
    set_random_seed(a.seed)
    clutter_removal.run(
        grasp_plan_fn=plan, logdir=a.out / "log", description="", scene=a.scene,
        object_set=f"{a.scene}/test", n=1, num_rounds=a.rounds, seed=a.seed,
        add_noise="dex", sideview=True, silence=True,
    )  # fmt: skip


if __name__ == "__main__":
    main()

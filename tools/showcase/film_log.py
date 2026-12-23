"""Simulate one turn of the film: a detector picks an object from a scene of GraspNet-1Billion.

    python film_log.py SCENE.npz gsnet OUT --meshes MESHES --urdf panda_v2.urdf [--yaw 90]

SCENE is written by compare_data.py, MESHES by objects.py, and ``panda_v2.urdf`` comes with
ManiSkill. The arm executes the highest-ranked grasp that fits the hand, points at least 20 degrees
below the horizontal and has a joint path. The script stops if the arm cannot carry the object to
the box. The arm follows joint trajectories in the physics of SAPIEN, and the objects are free
bodies that start at the poses of the dataset. OUT.npz holds the poses of all bodies at 60 Hz and the
grasps, OUT.json the rank of the executed grasp and whether the object reached the box.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sapien
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

HZ, KEEP = 240, 4  # simulation steps per second, steps per stored state
BASE = np.array([-0.56, 0.0, 0.0])
BOX, HALF, WALL = np.array([-0.06, 0.44, 0.0]), 0.14, 0.09  # center, half inner side, height
HOME = np.array([0.30, -0.35, 0.0, -2.55, 0.0, 2.20, 1.05])
LOW = np.array([-2.85, -1.72, -2.85, -3.02, -2.85, 0.02, -2.85])
HIGH = np.array([2.85, 1.72, 2.85, -0.10, 2.85, 3.70, 2.85])
FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])  # the hand is symmetric about its approach axis


def frame(rotation, at):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation, at
    return m


def to_pose(m):
    return sapien.Pose(
        np.asarray(m[:3, 3], np.float32), Rotation.from_matrix(m[:3, :3]).as_quat()[[3, 0, 1, 2]]
    )


class World:
    def __init__(self, meshes, urdf, ids, poses):
        self.scene = scene = sapien.Scene()
        scene.set_timestep(1 / HZ)
        grip = sapien.physx.PhysxMaterial(1.2, 1.0, 0.0)
        rough = sapien.physx.PhysxMaterial(0.6, 0.5, 0.0)
        ground = scene.create_actor_builder()
        ground.add_box_collision(sapien.Pose([0, 0, -0.05]), [2, 2, 0.05], rough)
        ground.build_static("table")
        box = scene.create_actor_builder()
        t = 0.003
        for half, off in (
            ([HALF, HALF, t], [0, 0, t]),
            ([HALF, t, WALL / 2], [0, HALF + t, WALL / 2]),
            ([HALF, t, WALL / 2], [0, -HALF - t, WALL / 2]),
            ([t, HALF, WALL / 2], [HALF + t, 0, WALL / 2]),
            ([t, HALF, WALL / 2], [-HALF - t, 0, WALL / 2]),
        ):
            box.add_box_collision(sapien.Pose(BOX + off), half, rough)
        box.build_static("box")
        self.objects = []
        for number, m in zip(ids, poses, strict=True):
            builder = scene.create_actor_builder()
            builder.add_multiple_convex_collisions_from_file(
                str(meshes / f"{int(number):03d}_parts.obj"), material=rough, density=400
            )
            builder.set_initial_pose(to_pose(m))
            body = builder.build(f"object_{int(number):03d}")
            part = body.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            part.set_linear_damping(0.5)
            part.set_angular_damping(2.0)
            part.set_solver_position_iterations(20)
            self.objects.append(body)
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        self.arm = loader.load(str(urdf))
        self.arm.set_root_pose(sapien.Pose(BASE))
        self.joints = self.arm.get_active_joints()
        for k, joint in enumerate(self.joints):
            stiff, damp, force = (12000, 900, 400) if k < 7 else (2500, 120, 45)
            joint.set_drive_properties(stiff, damp, force_limit=force)
        for link in self.arm.get_links():
            link.disable_gravity = True
            if "finger" in link.name:
                for shape in link.get_collision_shapes():
                    shape.set_physical_material(grip)
        self.links = self.arm.get_links()
        self.hand = next(i for i, link in enumerate(self.links) if link.name == "panda_hand")
        self.model = self.arm.create_pinocchio_model()
        self.q, self.opening = HOME.copy(), 0.04
        self.arm.set_qpos(np.r_[HOME, 0.04, 0.04])
        self.log_links, self.log_objects, self.steps = [], [], 0
        self.drive()

    def drive(self):
        for joint, x in zip(self.joints, [*self.q, self.opening, self.opening], strict=True):
            joint.set_drive_target(float(x))

    def step(self, seconds):
        for _ in range(round(seconds * HZ)):
            self.scene.step()
            self.record()

    def record(self):
        if self.steps % KEEP == 0:
            for log, bodies in ((self.log_links, self.links), (self.log_objects, self.objects)):
                log.append([np.r_[b.pose.p, b.pose.q] for b in bodies])
        self.steps += 1

    @property
    def now(self):
        return len(self.log_links)

    def poses(self):
        return np.array([b.get_pose().to_transformation_matrix() for b in self.objects])

    def solve(self, target, seed):
        """Joint angles near ``seed`` that bring the hand to ``target``, or None."""
        at = to_pose(frame(np.eye(3), -BASE) @ target)
        mask = np.array([1] * 7 + [0, 0])
        q, good, _ = self.model.compute_inverse_kinematics(
            self.hand,
            at,
            np.r_[seed, 0.04, 0.04],
            mask,
            eps=1e-4,
            max_iterations=300,
            dt=0.2,
            damp=1e-4,
        )
        q = q[:7]
        q = (q + np.pi) % (2 * np.pi) - np.pi
        q[5] += 2 * np.pi * (q[5] < LOW[5])
        return q if good and (q > LOW).all() and (q < HIGH).all() else None

    def line(self, start, end, seed, count=8):
        """Joint angles along a straight motion of the hand."""
        path = []
        for s in np.linspace(0, 1, count):
            q = self.solve(
                frame(start[:3, :3], start[:3, 3] + s * (end[:3, 3] - start[:3, 3])), seed
            )
            if q is None or (path and np.abs(q - path[-1]).max() > 0.35):
                return None
            path.append(q)
            seed = q
        return path

    def move(self, path, speed=2.0, least=0.25):
        """Follow joint waypoints with a smooth start and stop."""
        points = np.array([self.q, *path])
        gaps = np.maximum(np.abs(np.diff(points, axis=0)).max(1), 1e-6)
        points = points[np.r_[True, gaps > 1e-5]]
        s = np.r_[0, np.cumsum(gaps[gaps > 1e-5])]
        if len(points) < 2:
            return
        curve, total = PchipInterpolator(s / s[-1], points), max(least, 1.6 * s[-1] / speed)
        for x in np.arange(1, round(total * HZ) + 1) / round(total * HZ):
            self.q = curve(x * x * x * (10 - 15 * x + 6 * x * x))
            self.drive()
            self.scene.step()
            self.record()

    def fingers(self, opening, seconds):
        self.opening = opening
        self.drive()
        self.step(seconds)


def plan(world, hand):
    """The joint path of one pick, or None if the arm cannot do it."""
    best = None
    for turn in (np.eye(4), FLIP):
        goal = hand @ turn
        before = goal.copy()
        before[:3, 3] -= 0.10 * goal[:3, 2]
        after = goal.copy()
        after[2, 3] += 0.26
        if goal[2, 2] > -0.35:
            return None
        for seed in (
            HOME,
            HOME + np.array([0, 0.3, 0, 0, 0, 0.3, -1.2]),
            HOME + np.array([-0.5, 0.2, 0.3, 0, 0.3, 0.3, 0.8]),
        ):
            first = world.solve(before, seed)
            if first is None:
                continue
            down = world.line(before, goal, first)
            up = down and world.line(goal, after, down[-1], 10)
            if up:
                cost = np.abs(first - HOME).sum() + np.abs(up[-1] - HOME).sum()
                if best is None or cost < best[0]:
                    best = (cost, down, up)
    return best


def drop(world, held, lift):
    """Joint angles above the box that keep the hand level, close to ``lift``."""
    for tilt in (0.0, 0.6, -0.6, 1.2, -1.2, 1.8, -1.8, 2.4, -2.4, 3.1):
        turn = Rotation.from_euler("z", tilt).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        q = world.solve(frame(turn, BOX + np.array([0, 0, held])), lift + np.eye(7)[0])
        if q is not None and np.abs(q - lift).max() < 2.6:
            return q
    return None


def simulate(z, name, yaw, meshes, urdf, shown=16, ranks=50):
    """The states of one turn and its record. ``ranks``: how many grasps are tried."""
    center = z["poses"][:, :2, 3].mean(0)
    place = frame(Rotation.from_euler("z", yaw, degrees=True).as_matrix(), [0, 0, 0])
    place = place @ frame(np.eye(3), [-center[0], -center[1], 0.0])
    start = np.array([place @ m for m in z["poses"]])
    hands = np.array([place @ m for m in z[f"{name}_hand"]])
    widths, owner = z[f"{name}_width"], z[f"{name}_owner"]
    world = World(meshes, urdf, z["ids"], start)
    way = None
    for pick in range(min(ranks, len(hands))):
        way = plan(world, hands[pick]) if widths[pick] <= 0.08 else None
        if way is not None:
            break
    record = {"method": name, "yaw": yaw, "rank": pick + 1, "success": False}
    over = way and drop(world, 0.33, way[2][-1])
    if over is None:
        return None, record
    _, down, up = way
    thing = int(owner[pick])
    world.step(0.5)
    settled = world.poses()
    world.log_links.clear(), world.log_objects.clear()
    world.steps = 0
    world.step(0.1)
    world.fingers(min(widths[pick] / 2 + 0.006, 0.04), 0.02)
    world.move([down[0]], 2.4)
    world.move(down[1:], 1.2, 0.45)
    touch = world.now
    world.fingers(0.0, 0.30)
    world.move(up, 1.6, 0.5)
    lifted = world.poses()
    world.move([over], 2.4)
    world.fingers(0.04, 0.30)
    released = world.now
    world.move([HOME], 2.4)
    world.step(0.1)
    end = world.objects[thing].pose.p
    others = np.arange(len(start)) != thing

    def motion(x, y):
        return np.linalg.norm(x[:, :3, 3] - y[:, :3, 3], axis=1)

    record |= {
        "object": int(z["ids"][thing]),
        "success": bool(np.abs(end[:2] - BOX[:2]).max() < HALF),
        "touch": touch,
        "released": released,
        "states": world.now,
        "settled_mm": round(1000 * float(motion(settled, start)[thing]), 1),
        "pushed_mm": round(1000 * float(motion(lifted, settled)[others].max()), 1),
        "friction": round(float(z[f"{name}_friction"][pick]), 1),
        "box": [*BOX, HALF, WALL],
    }
    first = [pick, *(k for k in range(len(hands)) if k != pick)][:shown]
    return {
        "ids": z["ids"],
        "names": np.array([x.name for x in world.links]),
        "links": np.array(world.log_links, np.float32),
        "objects": np.array(world.log_objects, np.float32),
        "hands": hands[first],
        "widths": widths[first],
    }, record


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("method")
    ap.add_argument("out", type=Path)
    ap.add_argument("--meshes", type=Path, required=True)
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument(
        "--yaw", type=float, default=0.0, help="turn of the scene on the table, degrees"
    )
    a = ap.parse_args()
    states, record = simulate(np.load(a.scene), a.method, a.yaw, a.meshes, a.urdf)
    if states is None:
        raise SystemExit("the arm reaches no grasp")
    record["scene"] = a.scene.stem
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{a.out}.npz", **states)
    Path(f"{a.out}.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record))


if __name__ == "__main__":
    main()

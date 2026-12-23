"""The software renderer: geometry first, pixels second."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from grasppanda.apis import example_scene
from grasppanda.structures import GraspGroup
from grasppanda.visualization import (
    Camera,
    SceneRenderer,
    gripper_segments,
    orbit_cameras,
    render,
    save_gif,
    score_colors,
)
from grasppanda.visualization.raster import LightMaps, hemisphere, rasterize, splat, trace_capsules
from grasppanda.visualization.surface import build_surfaces, to_linear


def one_grasp(width: float = 0.08, depth: float = 0.03) -> GraspGroup:
    return GraspGroup(
        translation=torch.tensor([[0.1, 0.0, 0.5]]),
        rotation=torch.eye(3)[None],
        width=torch.tensor([width]),
        depth=torch.tensor([depth]),
        score=torch.tensor([0.9]),
    )


def test_camera_projects_the_target_to_the_image_centre():
    camera = Camera(
        eye=np.zeros(3), target=np.array([0.0, 0.0, 1.0]), up=np.array([0.0, -1.0, 0.0])
    )
    pixels, depth = camera.project(
        np.array([[0.0, 0.0, 2.0], [0.1, 0.0, 2.0], [0.0, 0.1, 2.0]]), (640, 480)
    )
    assert np.allclose(pixels[0], [320, 240]) and np.allclose(depth, 2.0)
    assert pixels[1, 0] > 320 and np.isclose(pixels[1, 1], 240)  # +x is right
    assert pixels[2, 1] > 240 and np.isclose(pixels[2, 0], 320)  # +y is down, as in a camera frame


def test_gripper_wireframe_has_the_declared_dimensions():
    grasp = one_grasp(width=0.08, depth=0.03)
    left, right, palm, stem = gripper_segments(grasp)[0]
    base = grasp.gripper.depth_base
    assert np.allclose(np.linalg.norm(left[1] - left[0]), 0.03 + base)  # finger length
    assert np.allclose(np.linalg.norm(palm[1] - palm[0]), 0.08)  # jaw opening
    assert np.allclose(left[1], [0.1 + 0.03, -0.04, 0.5]) and np.allclose(
        right[1], [0.13, 0.04, 0.5]
    )
    assert np.allclose(stem[1], [0.1 - base, 0.0, 0.5])  # stem ends at the palm centre


def test_score_colours_rank_from_slate_to_orange():
    colors = score_colors(np.array([0.1, 0.9, 0.5]))
    assert colors[0].tolist() == [157, 183, 211] and colors[1].tolist() == [232, 100, 27]
    assert score_colors(np.array([])).shape == (0, 3)
    assert score_colors(np.array([0.2])).tolist() == [[232, 100, 27]]  # the only one is the best
    # An ordered ramp: luminance falls with every step, so it also reads in grayscale.
    ramp = to_linear(score_colors(np.arange(10.0)))
    assert (np.diff(ramp @ np.array([0.2126, 0.7152, 0.0722])) < 0).all()


def test_render_draws_points_and_grasps():
    generator = np.random.default_rng(0)
    points = generator.uniform([-0.3, -0.2, 0.4], [0.3, 0.2, 0.6], size=(5000, 3))
    blank = render(points[:0], size=(160, 120))
    cloud = render(points, size=(160, 120))
    with_grasp = render(points, grasps=one_grasp(), size=(160, 120))
    assert cloud.size == (160, 120) and isinstance(cloud, Image.Image)
    assert np.asarray(blank).min() == 255  # nothing drawn on an empty scene
    assert (np.asarray(cloud) != 255).any()
    assert (np.asarray(cloud) != np.asarray(with_grasp)).any()
    assert np.array_equal(
        np.asarray(cloud), np.asarray(render(points, size=(160, 120)))
    )  # deterministic


def test_orbit_and_gif(tmp_path):
    points = np.random.default_rng(1).uniform([-0.3, -0.2, 0.4], [0.3, 0.2, 0.6], size=(2000, 3))
    cameras = orbit_cameras(points, frames=5)  # five distinct angles; a GIF merges equal frames
    assert len(cameras) == 5 and np.allclose(cameras[0].target, cameras[3].target)
    distances = [np.linalg.norm(camera.eye - camera.target) for camera in cameras]
    assert np.allclose(distances, distances[0])  # the swing keeps its radius
    frames = [render(points, camera=camera, size=(96, 72), supersample=1) for camera in cameras]
    path = save_gif(frames, tmp_path / "swing.gif")
    with Image.open(path) as gif:
        assert gif.n_frames == 5 and gif.size == (96, 72)


# ------------------------------------------------------------------------- raster


def test_the_nearest_triangle_wins_with_perspective_correct_weights():
    xy = torch.tensor([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]])
    faces = torch.tensor([[0, 1, 2], [1, 3, 2]])
    pixel, face, weight, near = rasterize(xy, torch.ones(4), faces, (8, 8))
    assert pixel.tolist() == list(range(64))  # no gap along the shared edge
    assert face[0] == 0 and face[-1] == 1 and torch.allclose(near, torch.ones(64))
    assert torch.allclose(weight.sum(dim=1), torch.ones(64))

    # A second square in front of the left half; a triangle behind the camera is left out.
    front = torch.tensor([[0.0, 0.0], [4.0, 0.0], [0.0, 8.0], [4.0, 8.0]])
    both = torch.cat([faces, faces + 4, torch.tensor([[0, 1, 8]])])
    inverse = torch.cat([torch.ones(4), torch.full((4,), 2.0), torch.tensor([-1.0])])
    points = torch.cat([xy, front, torch.zeros(1, 2)])
    _, face, _, near = rasterize(points, inverse, both, (8, 8))
    face, near = face.reshape(8, 8), near.reshape(8, 8)
    assert (face[:, :4] >= 2).all() and (face[:, 4:] < 2).all() and (near[:, :4] == 2.0).all()

    # Across a tilted triangle the middle of the picture is not the middle of the surface.
    _, _, weight, near = rasterize(xy[:3], torch.tensor([1.0, 0.5, 1.0]), faces[:1], (8, 8))
    assert torch.allclose(weight[4, 1] / weight[4, 0], torch.tensor(0.5 * 4.5 / 3.0))
    assert rasterize(xy - 100.0, torch.ones(4), faces, (8, 8))[0].numel() == 0


def test_a_capsule_has_round_ends_and_unit_normals():
    pixel, tube, normal, near = trace_capsules(
        np.array([[-0.1, 0.0, 1.0], [0.0, 0.0, -1.0]]),  # the second one is behind the camera
        np.array([[0.1, 0.0, 1.0], [0.1, 0.0, -1.0]]),
        np.array([0.02, 0.02]),
        focal=500.0,
        size=(200, 100),
    )
    mask = np.zeros(20000, dtype=bool)
    mask[pixel.numpy()] = True
    rows, columns = np.nonzero(mask.reshape(100, 200))
    assert (tube == 0).all()
    assert abs(np.ptp(rows) + 1 - 20) <= 2 and abs(np.ptp(columns) + 1 - 120) <= 2
    assert mask.reshape(100, 200)[:, columns.min()].sum() < 10  # round, not cut off
    assert torch.allclose(normal.norm(dim=1), torch.ones(len(normal)), atol=1e-4)
    assert abs(float(near.max()) - 1 / 0.98) < 1e-3  # the front of the tube


def test_discs_blend_into_a_closed_surface():
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 21), np.linspace(-0.1, 0.1, 21))
    centers = torch.from_numpy(np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)).float()
    normals = torch.tensor([[0.0, 0.0, -1.0]]).expand(len(centers), 3)
    values = centers[:, :1]
    pixel, blended, near = splat(
        centers, normals, torch.full((len(centers),), 0.012), values, 400.0, (80, 80)
    )
    assert len(pixel) == 6400 and torch.allclose(near, torch.ones(6400), atol=1e-4)
    row = blended.reshape(80, 80)[40]
    assert (row.diff() > -1e-4).all() and abs(float(row[40])) < 0.002  # a smooth ramp


def test_shadows_are_dark_below_an_occluder_and_soft_at_its_edge():
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, 101), np.linspace(-0.05, 0.05, 101))
    plate = np.stack([x, y, np.full_like(x, 0.03)], axis=-1).reshape(-1, 3)
    up = np.array([0.0, 0.0, 1.0])
    lights = hemisphere(32, up, half_angle=15.0)
    assert np.allclose(np.linalg.norm(lights, axis=1), 1.0) and (lights @ up > 0.96).all()
    maps = LightMaps(lights, np.full((32, 1), 1 / 32), torch.from_numpy(plate).float())
    spots = torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.2, 0.0, 0.0]])
    dark, edge, open_ = maps.light(spots, torch.tensor([[0.0, 0.0, 1.0]]).expand(3, 3))[:, 0]
    assert dark == 0.0 and 0.2 < edge < 0.8 and open_ > 0.95


# ------------------------------------------------------------------------ surfaces


def scene_cloud(size=(320, 180)):
    """The example scene as a cloud, its colors and its camera matrix."""
    scene = example_scene(size=size)
    v, u = np.nonzero(scene.depth > 0)
    z = scene.depth[v, u] / scene.depth_scale
    k = scene.intrinsics
    points = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=1)
    return points, scene.rgb[v, u], k, scene


def test_the_floor_is_the_table_and_the_mesh_what_stands_on_it():
    points, colors, k, scene = scene_cloud()
    stage, solid, floor, above = build_surfaces(points, colors, intrinsics=k)
    assert stage.has_floor
    up = scene.table_from_camera[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    assert stage.axes[2] @ up > 0.9999
    assert abs(stage.viewpoint[2] - 0.40) < 0.003  # the camera is 40 cm above the table
    heights = solid.vertices[:, 2].numpy()
    assert 0.105 < heights.max() < 0.115 and heights.min() > -0.002  # the tall box is 11 cm
    assert (above[:, 2] > 0).all()
    assert solid.faces.max() < len(solid.vertices)
    assert torch.allclose(solid.normals.norm(dim=1), torch.ones(len(heights)), atol=1e-3)
    # The table is closed below the objects and has faded out at the end of the floor.
    middle = np.round((above[:, :2].mean(axis=0) - floor.corner) / floor.texel).astype(int)
    assert floor.opacity[middle[1], middle[0]] > 0.95 and floor.opacity[0].max() < 1e-3
    assert np.isfinite(floor.albedo).all() and floor.albedo.min() > 0.4


def test_a_cloud_without_a_camera_matrix_gives_the_same_scene():
    points, colors, k, _ = scene_cloud()
    dense = build_surfaces(points, colors, intrinsics=k)
    chosen = np.sort(np.random.default_rng(0).choice(len(points), 12000, replace=False))
    stage, solid, _, above = build_surfaces(points[chosen], colors[chosen])
    assert stage.has_floor and stage.axes[2] @ dense[0].axes[2] > 0.999
    assert abs(float(solid.vertices[:, 2].max()) - float(dense[1].vertices[:, 2].max())) < 0.01
    assert np.abs(above.mean(axis=0) - dense[3].mean(axis=0)).max() < 0.02
    # A sparse sample of the pixels of an image is no image: it takes the same path.
    sparse = build_surfaces(points[chosen[::3]], colors[chosen[::3]], intrinsics=k)
    assert len(sparse[1].vertices) > 0


def test_clouds_without_a_table_or_a_surface_are_drawn_or_left_blank():
    generator = np.random.default_rng(0)
    ball = generator.normal(size=(4000, 3))
    ball = 0.05 * ball / np.linalg.norm(ball, axis=1, keepdims=True)
    for center in ([0.0, 0.0, 0.5], [0.0, 0.0, 0.0]):  # also around the origin of the sensor
        stage, solid, floor, _ = build_surfaces(ball + center)
        assert not stage.has_floor and floor is None and len(solid.faces) > 100
    assert build_surfaces(np.zeros((0, 3)))[1] is None
    for degenerate in (np.full((1, 3), 0.5), np.full((100, 3), 0.5), np.full((9, 3), np.nan)):
        assert render(degenerate, size=(64, 48)).size == (64, 48)


# ------------------------------------------------------------------------- picture


def test_a_grasp_of_width_zero_is_drawn():
    """The heads clamp the width to 0 or more, so a closed gripper is a normal prediction."""
    points, colors, k, _ = scene_cloud()
    picture = render(points, colors, one_grasp(width=0.0), intrinsics=k, size=(96, 72))
    assert picture.size == (96, 72) and np.asarray(picture).std() > 0


def test_a_scene_is_prepared_once_and_drawn_like_render_draws_it():
    points, colors, k, _ = scene_cloud()
    grasp = one_grasp()
    scene = SceneRenderer(points, colors, grasp, intrinsics=k, top_k=30)
    camera = scene.camera()
    first = np.asarray(scene.draw(camera, size=(200, 150)))
    scene.draw(orbit_cameras(points, 4, base=camera)[1], size=(96, 72))
    assert np.array_equal(first, np.asarray(scene.draw(camera, size=(200, 150))))
    single = render(points, colors, grasp, intrinsics=k, size=(200, 150), camera=camera, top_k=30)
    assert np.array_equal(first, np.asarray(single))
    assert (first[:8, :8] == 255).all()  # the page stays white around the scene

    dark = np.asarray(scene.draw(camera, size=(200, 150), background=(20, 24, 30)))
    assert (dark[:4, :4] == (20, 24, 30)).all()


def test_the_automatic_view_is_upright_and_holds_all_objects_and_grasps():
    points, colors, k, scene = scene_cloud()
    renderer = SceneRenderer(points, colors, one_grasp(), intrinsics=k)
    camera = renderer.camera(aspect=4 / 3)
    on_objects = points[scene.mask[np.nonzero(scene.depth > 0)] > 0]
    subject = np.concatenate([on_objects, gripper_segments(one_grasp()).reshape(-1, 3)])
    pixels, depth = camera.project(subject, (400, 300))
    assert (depth > 0).all() and (pixels > 0).all() and (pixels < [400, 300]).all()
    assert np.ptp(pixels, axis=0).max() > 280  # and is not far away
    up = scene.table_from_camera[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    assert abs(camera.rotation()[0] @ up) < 1e-3  # the horizon is level


def test_grippers_are_hidden_by_what_is_in_front_and_the_best_one_stands_out():
    points, colors, k, _ = scene_cloud()

    def pixels(offset: float, count: int = 1) -> np.ndarray:
        grasps = GraspGroup(
            translation=torch.tensor([[0.0, 0.0, offset]]).expand(count, 3).clone()
            + 0.05 * torch.arange(count)[:, None] * torch.tensor([[1.0, 0.0, 0.0]]),
            rotation=torch.eye(3).expand(count, 3, 3).clone(),
            width=torch.full((count,), 0.08),
            depth=torch.full((count,), 0.03),
            score=torch.linspace(0.9, 0.1, count),
        )
        eye = Camera(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
        picture = render(points, colors, grasps, intrinsics=k, camera=eye, size=(320, 240))
        return np.asarray(picture).astype(int)

    def orange(picture: np.ndarray) -> int:
        red, green, blue = picture[..., 0], picture[..., 1], picture[..., 2]
        return int(((red > 190) & (red - blue > 120) & (green < 150)).sum())

    assert orange(pixels(0.3)) > orange(pixels(1.5)) + 200  # below the table it is out of sight
    scene = SceneRenderer(points, colors, one_grasp(), intrinsics=k)
    assert scene._opacity.tolist() == [1.0] * 4
    ten = GraspGroup(
        translation=torch.zeros(10, 3) + torch.tensor([0.0, 0.0, 0.4]),
        rotation=torch.eye(3).expand(10, 3, 3).clone(),
        width=torch.full((10,), 0.08),
        depth=torch.full((10,), 0.03),
        score=torch.linspace(0.1, 0.9, 10),
    )
    scene = SceneRenderer(points, colors, ten, intrinsics=k, top_k=None)
    assert len(scene._tubes) == 40 and scene._radii[0] == scene._radii.max()
    assert (np.diff(scene._radii) <= 0).all() and (np.diff(scene._opacity.numpy()) <= 0).all()
    assert scene._opacity.min() > 0.3  # every grasp that is drawn can be seen
    assert len(SceneRenderer(points, colors, ten, intrinsics=k, top_k=4)._tubes) == 16


def test_a_gif_keeps_the_white_page_and_the_color_of_small_objects(tmp_path):
    frames = []
    for shift in range(3):
        frame = np.full((60, 80, 3), 255, dtype=np.uint8)
        frame[20:50, :] = np.linspace(120, 250, 80).astype(np.uint8)[None, :, None]
        frame[5:9, 10 + shift : 14 + shift] = (120, 60, 160)
        frames.append(Image.fromarray(frame))
    with Image.open(save_gif(frames, tmp_path / "small.gif")) as gif:
        for index in range(3):
            gif.seek(index)
            shown = np.asarray(gif.convert("RGB")).astype(int)
            assert (shown[:4] == 255).all()
            assert np.abs(shown[6, 11 + index] - (120, 60, 160)).max() <= 8

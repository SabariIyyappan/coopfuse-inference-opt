"""End-to-end check of the V2X-Sim loader on a tiny synthetic dataset in exact nuScenes format.

World: ego vehicle id_1 at x=0 facing +x; neighbor id_2 at x=20 facing -x (yaw = pi); an RSU id_0.
Car A at x=30 is hit only by the neighbor's LiDAR (-> occluded for the ego, label 2).
Car B at (8, 5) is hit by the ego's LiDAR (-> visible, label 1). A pedestrian must be ignored.
"""
import json
import math
import os

import numpy as np
import torch

from coopfuse.data.v2xsim import RES, GRID, V2XSimCoop, preprocess
from coopfuse.models.pipeline import CoopPerception
from coopfuse.train import bev_loss

H = 1.8  # LiDAR mounting height in the vehicle frame


def _quat_yaw(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _box_points(center, size, n, rng):
    w, l, h = size
    local = (rng.random((n, 3)) - 0.5) * np.array([l, w, h])
    return local + np.array(center)


def _to_lidar(p_world, pos, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    d = p_world - np.array([pos[0], pos[1], H])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)


def make_fixture(root, n_samples=2):
    rng = np.random.default_rng(0)
    v = os.path.join(root, "v2.0-mini")
    os.makedirs(v, exist_ok=True)
    agents = {0: ((10.0, 10.0), 0.0), 1: ((0.0, 0.0), 0.0), 2: ((20.0, 0.0), math.pi)}
    car_a = ((30.0, 0.0, 0.75), (2.0, 4.5, 1.5))
    car_b = ((8.0, 5.0, 0.75), (2.0, 4.5, 1.5))
    T = {k: [] for k in ["scene", "sample", "sample_data", "ego_pose", "calibrated_sensor",
                         "sensor", "instance", "category", "sample_annotation"]}
    T["category"] = [{"token": "cat_car", "name": "vehicle.car"},
                     {"token": "cat_ped", "name": "human.pedestrian.adult"}]
    T["instance"] = [{"token": "inst_a", "category_token": "cat_car"},
                     {"token": "inst_b", "category_token": "cat_car"},
                     {"token": "inst_p", "category_token": "cat_ped"}]
    for i in agents:
        T["sensor"].append({"token": f"sen{i}", "channel": f"LIDAR_TOP_id_{i}"})
        T["calibrated_sensor"].append({"token": f"cs{i}", "sensor_token": f"sen{i}",
                                       "translation": [0, 0, H], "rotation": [1, 0, 0, 0]})
    T["sensor"].append({"token": "cam1", "channel": "CAM_FRONT_id_1"})
    T["calibrated_sensor"].append({"token": "cscam", "sensor_token": "cam1",
                                   "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]})
    T["scene"] = [{"token": "sc", "name": "scene_5", "first_sample_token": "smp0"}]
    for s in range(n_samples):
        T["sample"].append({"token": f"smp{s}", "next": f"smp{s + 1}" if s + 1 < n_samples else ""})
        for i, (pos, yaw) in agents.items():
            T["ego_pose"].append({"token": f"ep{s}_{i}", "translation": [pos[0], pos[1], 0.0],
                                  "rotation": _quat_yaw(yaw)})
            fn = f"sweeps/LIDAR_TOP_id_{i}/s{s}.pcd.bin"
            T["sample_data"].append({"token": f"sd{s}_{i}", "sample_token": f"smp{s}",
                                     "ego_pose_token": f"ep{s}_{i}", "calibrated_sensor_token": f"cs{i}",
                                     "filename": fn, "is_key_frame": True})
            ground = np.c_[(rng.random((3000, 2)) - 0.5) * 60 + np.array(pos), np.zeros(3000)]
            world = [ground]
            if i == 1:
                world.append(_box_points(*car_b, 400, rng))
            if i == 2:
                world.append(_box_points(*car_a, 400, rng))
            pw = np.concatenate(world)
            pl = _to_lidar(pw, pos, yaw)
            pts = np.c_[pl, rng.random(len(pl)), np.zeros(len(pl))].astype(np.float32)  # 5 floats
            os.makedirs(os.path.join(root, os.path.dirname(fn)), exist_ok=True)
            pts.tofile(os.path.join(root, fn))
        T["sample_data"].append({"token": f"cam{s}", "sample_token": f"smp{s}", "ego_pose_token": f"ep{s}_1",
                                 "calibrated_sensor_token": "cscam", "filename": "x.jpg", "is_key_frame": True})
        for name, (c, size) in (("a", car_a), ("b", car_b)):
            T["sample_annotation"].append({"token": f"ann{s}{name}", "sample_token": f"smp{s}",
                                           "instance_token": f"inst_{name}", "translation": list(c),
                                           "size": list(size), "rotation": _quat_yaw(0.0)})
        T["sample_annotation"].append({"token": f"ann{s}p", "sample_token": f"smp{s}",
                                       "instance_token": "inst_p", "translation": [5, -5, 0.9],
                                       "size": [0.6, 0.6, 1.8], "rotation": _quat_yaw(0.0)})
    for k, rows in T.items():
        json.dump(rows, open(os.path.join(v, f"{k}.json"), "w"))


def _cell(x, y):
    half = GRID * RES / 2
    return int((x + half) // RES), int((y + half) // RES)


def test_preprocess_labels_and_alignment(tmp_path):
    root, cache = str(tmp_path / "raw"), str(tmp_path / "cache")
    make_fixture(root)
    preprocess(root, "v2.0-mini", cache)
    index = json.load(open(os.path.join(cache, "index.json")))
    assert len(index) == 2 and index[0]["ids"] == [1, 2], "RSU (id_0) and cameras excluded"

    z = np.load(os.path.join(cache, index[0]["file"]))
    lab_ego = z["labels"][0]
    assert lab_ego[_cell(30.0, 0.0)] == 2, "car A: only the neighbor sees it -> occluded"
    assert lab_ego[_cell(8.0, 5.0)] == 1, "car B: ego sees it -> visible"
    assert lab_ego[_cell(5.0, -5.0)] == 0, "pedestrian ignored"
    lab_nbr = z["labels"][1]     # neighbor at x=20 facing -x: car A (x=30) is 10 m *behind* it
    assert lab_nbr[_cell(-10.0, 0.0)] == 1 and lab_nbr[_cell(10.0, 0.0)] == 0

    ds = V2XSimCoop(cache, "train", neighbor_dropout=0.0)
    item = ds[0]                                  # ego = vehicle 1
    assert item["agent_valid"].tolist() == [True, True, False, False]
    R, t = item["R"][1].double(), item["t"][1].double()
    torch.testing.assert_close(t, torch.tensor([20.0, 0.0, 0.0], dtype=torch.float64), atol=1e-5, rtol=0)
    # neighbor's car-A points must land on car A's location in the ego frame
    pts = torch.from_numpy(z["points"][1, :, :3].astype(np.float64))
    ego = pts @ R.T + t
    above_ground = ego[:, 2] > -H + 0.05            # ground is at z = -H in the LiDAR frame
    near_a = ego[((ego[:, 0] - 30).abs() < 2.5) & above_ground]
    assert len(near_a) > 50 and (near_a[:, 1].abs() < 1.5).all()


def test_one_training_step_on_fixture(tmp_path):
    root, cache = str(tmp_path / "raw"), str(tmp_path / "cache")
    make_fixture(root)
    preprocess(root, "v2.0-mini", cache)
    ds = V2XSimCoop(cache, "train")
    b = torch.utils.data.default_collate([ds[0], ds[0]])
    m = CoopPerception()
    logits = m(b["points"], b["R"], b["t"], b["agent_valid"], b["fps1"], b["fps2"])
    assert logits.shape == (2, GRID, GRID)
    loss = bev_loss(logits, b["label"])
    loss.backward()
    assert torch.isfinite(loss)


def test_splits_are_disjoint_and_nonempty(tmp_path):
    root, cache = str(tmp_path / "raw"), str(tmp_path / "cache")
    make_fixture(root, n_samples=10)
    preprocess(root, "v2.0-mini", cache)
    files = {s: {f for f, _ in V2XSimCoop(cache, s).items} for s in ("train", "val", "test")}
    assert all(files.values()), {k: len(v) for k, v in files.items()}   # float 0.7+0.1 regression
    assert not (files["train"] & files["val"]) and not (files["train"] & files["test"])

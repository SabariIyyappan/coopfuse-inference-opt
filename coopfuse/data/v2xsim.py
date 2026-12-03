"""V2X-Sim 2.0 (nuScenes-format) loader, preprocessing cache, and training dataset.

Reads the nuScenes JSON tables directly (no nuscenes-devkit dependency). Conventions:
  * LiDAR channels are `LIDAR_TOP_id_<n>`; id_0 is the road-side unit (excluded: the
    resume/plan defines "3 vehicles" as ego + up to 3 connected *vehicles*), id_1..id_5 vehicles.
  * Pose of a LiDAR in world: T_world_lidar = T_world_egopose @ T_egopose_sensor.
  * Annotations are world-frame boxes (center, size = (w, l, h), rotation quaternion).

Commands
  python -m coopfuse.data.v2xsim inspect    --root /path/V2X-Sim-2.0-mini --version v2.0-mini
  python -m coopfuse.data.v2xsim preprocess --root ... --version ... --out cache/v2xsim_mini
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict

import numpy as np
import torch

from coopfuse.geometry.se3 import make_pose, quat_to_rotmat, relative_transform
from coopfuse.models.point_transformer import farthest_point_sample

LIDAR_RE = re.compile(r"^LIDAR_TOP_id_(\d+)$")
N_POINTS, N_DENSE, N_MSG = 2048, 512, 128
GRID, RES = 128, 0.8
COMM_RANGE = 70.0
OCCLUDED_MAX_HITS = 10


# ----------------------------------------------------------------------------- tables
class Tables:
    def __init__(self, root: str, version: str):
        self.root = root
        d = os.path.join(root, version)
        load = lambda n: json.load(open(os.path.join(d, f"{n}.json")))  # noqa: E731
        self.scene = load("scene")
        self.sample = {r["token"]: r for r in load("sample")}
        self.ego_pose = {r["token"]: r for r in load("ego_pose")}
        self.calib = {r["token"]: r for r in load("calibrated_sensor")}
        self.sensor = {r["token"]: r for r in load("sensor")}
        self.instance = {r["token"]: r for r in load("instance")}
        self.category = {r["token"]: r for r in load("category")}
        self.sd_by_sample = defaultdict(list)
        for r in load("sample_data"):
            if r.get("is_key_frame", True):
                self.sd_by_sample[r["sample_token"]].append(r)
        self.ann_by_sample = defaultdict(list)
        for r in load("sample_annotation"):
            self.ann_by_sample[r["sample_token"]].append(r)

    def channel(self, sd) -> str:
        return self.sensor[self.calib[sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]

    def scene_samples(self, scene):
        tok, out = scene["first_sample_token"], []
        while tok:
            out.append(self.sample[tok])
            tok = self.sample[tok]["next"]
        return out

    def lidar_pose(self, sd) -> torch.Tensor:
        ep, cs = self.ego_pose[sd["ego_pose_token"]], self.calib[sd["calibrated_sensor_token"]]
        T_we = make_pose(quat_to_rotmat(torch.tensor(ep["rotation"], dtype=torch.float64)),
                         torch.tensor(ep["translation"], dtype=torch.float64))
        T_es = make_pose(quat_to_rotmat(torch.tensor(cs["rotation"], dtype=torch.float64)),
                         torch.tensor(cs["translation"], dtype=torch.float64))
        return T_we @ T_es

    def vehicles(self, sample) -> dict[int, dict]:
        """agent id (>=1) -> LiDAR sample_data record."""
        out = {}
        for sd in self.sd_by_sample[sample["token"]]:
            m = LIDAR_RE.match(self.channel(sd))
            if m and int(m.group(1)) >= 1:
                out[int(m.group(1))] = sd
        return out

    def load_points(self, sd) -> np.ndarray:
        raw = np.fromfile(os.path.join(self.root, sd["filename"]), dtype=np.float32)
        cols = 5 if raw.size % 5 == 0 else 4      # nuScenes uses 5 (x,y,z,i,ring); fall back to 4
        return raw.reshape(-1, cols)[:, :4]


# ----------------------------------------------------------------------------- geometry helpers
def voxel_pool(pts: np.ndarray, n: int, voxel: float, rng: np.random.Generator,
               max_range: float = COMM_RANGE) -> np.ndarray:
    """Range crop -> mean-pool per voxel -> sample exactly n points (with replacement if short)."""
    pts = pts[np.linalg.norm(pts[:, :2], axis=1) < max_range]
    if len(pts) == 0:
        return np.zeros((n, 4), np.float32)
    keys = np.floor(pts[:, :3] / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv).astype(np.float32)
    pooled = np.stack([np.bincount(inv, weights=pts[:, c]) / cnt for c in range(4)], 1)
    idx = rng.choice(len(pooled), n, replace=len(pooled) < n)
    return pooled[idx].astype(np.float32)


def boxes_in_frame(anns, T_world_lidar: torch.Tensor, tables: Tables):
    """Vehicle boxes in the given LiDAR frame -> array [n, 7] (x, y, z, w, l, h, yaw)."""
    T_lw = torch.linalg.inv(T_world_lidar)
    out = []
    for a in anns:
        cat = tables.category[tables.instance[a["instance_token"]]["category_token"]]["name"]
        if not cat.startswith("vehicle"):
            continue
        Rw = quat_to_rotmat(torch.tensor(a["rotation"], dtype=torch.float64))
        c = T_lw[:3, :3] @ torch.tensor(a["translation"], dtype=torch.float64) + T_lw[:3, 3]
        Rl = T_lw[:3, :3] @ Rw
        yaw = math.atan2(Rl[1, 0].item(), Rl[0, 0].item())
        w, l, h = a["size"]
        out.append([*c.tolist(), w, l, h, yaw])
    return np.asarray(out, np.float64).reshape(-1, 7)


def points_in_boxes(pts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Number of points inside each box (BEV rectangle + z extent)."""
    counts = np.zeros(len(boxes), np.int64)
    for i, (x, y, z, w, l, h, yaw) in enumerate(boxes):
        d = pts[:, :3] - np.array([x, y, z])
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        counts[i] = np.sum((np.abs(lx) <= l / 2) & (np.abs(ly) <= w / 2) & (np.abs(d[:, 2]) <= h / 2))
    return counts


def rasterize(boxes: np.ndarray, occluded: np.ndarray, grid=GRID, res=RES) -> np.ndarray:
    """uint8 [grid, grid] indexed [ix (x fwd), iy (y left)]: 0 bg, 1 visible veh, 2 occluded veh.
    Same cell convention as models/bev_head.scatter_mean_bev."""
    half = grid * res / 2
    centers = -half + (np.arange(grid) + 0.5) * res
    X, Y = np.meshgrid(centers, centers, indexing="ij")
    lab = np.zeros((grid, grid), np.uint8)
    for (x, y, _, w, l, _, yaw), occ in zip(boxes, occluded):
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = X - x, Y - y
        inside = (np.abs(c * dx + s * dy) <= l / 2) & (np.abs(-s * dx + c * dy) <= w / 2)
        lab[inside] = np.maximum(lab[inside], 2 if occ else 1)
    return lab


# ----------------------------------------------------------------------------- preprocessing
def preprocess(root, version, out, voxel=0.25, seed=0, scenes=None):
    t = Tables(root, version)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    index = []
    for scene in t.scene:
        if scenes and scene["name"] not in scenes:
            continue
        for fi, sample in enumerate(t.scene_samples(scene)):
            veh = t.vehicles(sample)
            if not veh:
                continue
            ids = sorted(veh)
            poses = torch.stack([t.lidar_pose(veh[i]) for i in ids])
            raw = {i: t.load_points(veh[i]) for i in ids}
            pts = np.stack([voxel_pool(raw[i], N_POINTS, voxel, rng) for i in ids])
            xyz = torch.from_numpy(pts[..., :3]).float()
            fps1 = farthest_point_sample(xyz, N_DENSE)
            fps2 = farthest_point_sample(torch.gather(xyz, 1, fps1[..., None].expand(-1, -1, 3)), N_MSG)
            labels = []
            for j, i in enumerate(ids):
                boxes = boxes_in_frame(t.ann_by_sample[sample["token"]], poses[j], t)
                boxes = boxes[np.hypot(boxes[:, 0], boxes[:, 1]) > 2.0]   # drop the ego's own box
                occ = points_in_boxes(raw[i], boxes) < OCCLUDED_MAX_HITS
                labels.append(rasterize(boxes, occ))
            name = f"{scene['name']}_{fi:04d}.npz"
            np.savez_compressed(
                os.path.join(out, name), ids=np.array(ids), points=pts.astype(np.float16),
                poses=poses.numpy(), fps1=fps1.numpy().astype(np.int16),
                fps2=fps2.numpy().astype(np.int16), labels=np.stack(labels))
            index.append({"file": name, "scene": scene["name"], "frame": fi, "ids": ids})
            print(f"{name}: vehicles={ids} raw_pts={[len(raw[i]) for i in ids]}")
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)


def inspect(root, version):
    t = Tables(root, version)
    print("scenes:", [s["name"] for s in t.scene])
    s0 = t.scene_samples(t.scene[0])[0]
    chans = sorted(t.channel(sd) for sd in t.sd_by_sample[s0["token"]])
    print("channels in first sample:", chans)
    veh = t.vehicles(s0)
    for i, sd in veh.items():
        raw = np.fromfile(os.path.join(root, sd["filename"]), dtype=np.float32)
        print(f"vehicle {i}: file={sd['filename']} floats={raw.size} %5={raw.size % 5} %4={raw.size % 4}")
        print("   pose translation:", t.lidar_pose(sd)[:3, 3].tolist())
    cats = defaultdict(int)
    for a in t.ann_by_sample[s0["token"]]:
        cats[t.category[t.instance[a["instance_token"]]["category_token"]]["name"]] += 1
    print("annotation categories:", dict(cats))


# ----------------------------------------------------------------------------- dataset
class V2XSimCoop(torch.utils.data.Dataset):
    """One example = (frame, ego vehicle). Neighbors: other vehicles within COMM_RANGE;
    train -> random subset of <=K (COOPERNAUT-style random choice) + random neighbor dropout;
    eval  -> the K nearest, deterministic."""

    def __init__(self, cache_dir, split, K=3, split_frac=(0.7, 0.1), neighbor_dropout=0.2,
                 max_neighbors=None, seed=0):
        index = json.load(open(os.path.join(cache_dir, "index.json")))
        scenes = sorted({r["scene"] for r in index})
        if len(scenes) >= 5:          # split by scene (no leakage across a scene)
            n = len(scenes)
            a, b = round(split_frac[0] * n), round((split_frac[0] + split_frac[1]) * n)
            keep = {"train": scenes[:a], "val": scenes[a:b], "test": scenes[b:]}[split]
            rows = [r for r in index if r["scene"] in keep]
        else:                          # mini split: one scene -> contiguous frame blocks (debug only)
            n = len(index)
            a, b = round(split_frac[0] * n), round((split_frac[0] + split_frac[1]) * n)
            rows = {"train": index[:a], "val": index[a:b], "test": index[b:]}[split]
        self.dir, self.K, self.train = cache_dir, K, split == "train"
        self.neighbor_dropout = neighbor_dropout if self.train else 0.0
        self.max_neighbors = K if max_neighbors is None else max_neighbors
        self.items = [(r["file"], j) for r in rows for j in range(len(r["ids"]))]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, e = self.items[i]
        z = np.load(os.path.join(self.dir, f))
        poses = torch.from_numpy(z["poses"])
        dist = (poses[:, :3, 3] - poses[e, :3, 3]).norm(dim=-1).numpy()
        cand = [j for j in np.argsort(dist) if j != e and dist[j] < COMM_RANGE]
        if self.train:
            self.rng.shuffle(cand)
            cand = [j for j in cand if self.rng.random() >= self.neighbor_dropout]
        nbrs = cand[: min(self.K, self.max_neighbors)]
        A = self.K + 1
        slots = [e] + nbrs
        pts = torch.zeros(A, N_POINTS, 4)
        fps1 = torch.zeros(A, N_DENSE, dtype=torch.long)
        fps2 = torch.zeros(A, N_MSG, dtype=torch.long)
        R = torch.eye(3).repeat(A, 1, 1)
        t = torch.zeros(A, 3)
        agent_valid = torch.zeros(A, dtype=torch.bool)
        for s, j in enumerate(slots):
            pts[s] = torch.from_numpy(z["points"][j].astype(np.float32))
            fps1[s] = torch.from_numpy(z["fps1"][j].astype(np.int64))
            fps2[s] = torch.from_numpy(z["fps2"][j].astype(np.int64))
            Rj, tj = relative_transform(poses[e], poses[j])
            R[s], t[s] = Rj.float(), tj.float()
            agent_valid[s] = True
        lab = torch.from_numpy(z["labels"][e].astype(np.int64))
        return {"points": pts, "fps1": fps1, "fps2": fps2, "R": R, "t": t,
                "agent_valid": agent_valid, "label": lab, "n_neighbors": len(nbrs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect", "preprocess"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--version", default="v2.0-mini")
    ap.add_argument("--out", default="cache/v2xsim")
    ap.add_argument("--scenes", nargs="*", default=None)
    a = ap.parse_args()
    if a.cmd == "inspect":
        inspect(a.root, a.version)
    else:
        preprocess(a.root, a.version, a.out, scenes=a.scenes)


if __name__ == "__main__":
    main()

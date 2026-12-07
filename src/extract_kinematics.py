import argparse
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


VEHICLE_CLASSES = {2: "carro", 3: "moto", 5: "onibus", 7: "caminhao"}


def normalize_01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def box_roi_energy(smap_norm: np.ndarray, xyxy: tuple[float, float, float, float], w: int, h: int) -> float:
    gh, gw = smap_norm.shape
    x1, y1, x2, y2 = xyxy
    gx1 = max(0, min(gw - 1, int(np.floor((x1 / w) * gw))))
    gy1 = max(0, min(gh - 1, int(np.floor((y1 / h) * gh))))
    gx2 = max(gx1 + 1, min(gw, int(np.ceil((x2 / w) * gw))))
    gy2 = max(gy1 + 1, min(gh, int(np.ceil((y2 / h) * gh))))
    patch = smap_norm[gy1:gy2, gx1:gx2]
    if patch.size == 0:
        return 0.0
    return float(0.6 * patch.max() + 0.4 * patch.mean())


def extract_video_kinematics(
    npz_path: Path,
    yolo_model: YOLO,
    device: str,
) -> dict:
    data = np.load(npz_path, allow_pickle=False)
    video_path = Path(str(data["video_path"][0]))
    spatial_maps = data["spatial_maps"]
    window_times = data["window_times"]
    n_win = len(window_times)
    max_t = float(window_times[-1, 1])

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    diag = float(np.hypot(width, height)) + 1e-6

    step = max(1, int(round(fps / 10.0)))
    tracks_pos: dict[int, deque[tuple[float, float, float]]] = defaultdict(lambda: deque(maxlen=12))
    tracks_speed: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=8))
    tracks_vec: dict[int, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=8))

    all_vectors = []
    all_speeds = []
    per_win_samples: list[list[dict]] = [[] for _ in range(n_win)]

    yolo_model.predictor = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cur_t = frame_idx / fps
        if cur_t > max_t + 0.5:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue

        w_idx = int(np.argmin(np.abs(window_times.mean(axis=1) - cur_t)))
        smap_norm = normalize_01(spatial_maps[w_idx])

        results = yolo_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=0.22,
            iou=0.5,
            device=device,
            verbose=False,
        )

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            ids_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.arange(len(xyxy_arr)) * -1 - 1

            for xyxy, cls_id, tid in zip(xyxy_arr, cls_arr, ids_arr):
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                speed = 0.0
                accel = 0.0
                angle_change = 0.0
                vx, vy = 0.0, 0.0

                if tid >= 0:
                    hist = tracks_pos[int(tid)]
                    if len(hist) >= 1:
                        px, py, pt = hist[-1]
                        dt = max(cur_t - pt, 1e-3)
                        vx = (cx - px) / (diag * dt)
                        vy = (cy - py) / (diag * dt)
                        speed = float(np.hypot(vx, vy))
                        if speed > 0.02:
                            all_vectors.append((vx / speed, vy / speed))
                            all_speeds.append(speed)
                            tracks_vec[int(tid)].append((vx / speed, vy / speed))

                        if len(tracks_speed[int(tid)]) >= 1:
                            accel = abs(speed - tracks_speed[int(tid)][-1])
                        tracks_speed[int(tid)].append(speed)

                        if len(tracks_vec[int(tid)]) >= 2:
                            ux1, uy1 = tracks_vec[int(tid)][-2]
                            ux2, uy2 = tracks_vec[int(tid)][-1]
                            cos_a = float(np.clip(ux1 * ux2 + uy1 * uy2, -1.0, 1.0))
                            angle_change = 1.0 - cos_a
                    hist.append((cx, cy, cur_t))

                roi_e = box_roi_energy(smap_norm, (x1, y1, x2, y2), width, height)
                per_win_samples[w_idx].append(
                    {
                        "tid": int(tid),
                        "cls_id": int(cls_id),
                        "speed": speed,
                        "accel": accel,
                        "angle_change": angle_change,
                        "vx": vx,
                        "vy": vy,
                        "roi_energy": roi_e,
                    }
                )
        frame_idx += 1

    cap.release()

    median_speed = float(np.median(all_speeds)) if len(all_speeds) >= 5 else 0.12
    median_speed = max(median_speed, 0.05)

    dom_vec = None
    if len(all_vectors) >= 10:
        vecs = np.array(all_vectors, dtype=np.float32)
        mean_v = vecs.mean(axis=0)
        norm_v = float(np.linalg.norm(mean_v))
        if norm_v > 0.35:
            dom_vec = mean_v / norm_v

    kin_features = np.zeros((n_win, 6), dtype=np.float32)
    for wi in range(n_win):
        samples = per_win_samples[wi]
        if not samples:
            continue
        speeds = [s["speed"] for s in samples]
        accels = [s["accel"] for s in samples]
        angles = [s["angle_change"] for s in samples]
        rois = [s["roi_energy"] for s in samples if s["speed"] > 0.015]
        has_moto = 1.0 if any(s["cls_id"] == 3 for s in samples) else 0.0

        wrong_way = 0.0
        if dom_vec is not None:
            for s in samples:
                if s["speed"] > 0.05:
                    ux, uy = s["vx"] / s["speed"], s["vy"] / s["speed"]
                    alignment = ux * float(dom_vec[0]) + uy * float(dom_vec[1])
                    if alignment < -0.5:
                        wrong_way = max(wrong_way, -alignment)

        kin_features[wi, 0] = min(5.0, float(max(speeds)) / median_speed)
        kin_features[wi, 1] = min(5.0, float(max(accels)) / median_speed)
        kin_features[wi, 2] = float(max(angles))
        kin_features[wi, 3] = wrong_way
        kin_features[wi, 4] = float(max(rois)) if rois else float(max(s["roi_energy"] for s in samples))
        kin_features[wi, 5] = has_moto

    return {
        "kin_features": kin_features,
        "median_speed": np.array([median_speed], dtype=np.float32),
        "has_dominant_flow": np.array([1 if dom_vec is not None else 0], dtype=np.int64),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ucf-features-dir", type=Path, default=Path("outputs_ucf/features/test"))
    parser.add_argument("--street-features-dir", type=Path, default=Path("outputs_clean/features"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_system/kinematics"))
    parser.add_argument("--yolo-weights", type=str, default="yolo11s.pt")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {args.yolo_weights} on device={device}...", flush=True)
    yolo_model = YOLO(args.yolo_weights)

    jobs = []
    for label in ["normal", "anomaly"]:
        for npz in sorted((args.ucf_features_dir / label).glob("*.npz")):
            jobs.append((f"ucf_{label}", npz))
    for npz in sorted(args.street_features_dir.glob("normal__*.npz")):
        jobs.append(("street_hard_normal", npz))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for idx, (group, npz_path) in enumerate(jobs, start=1):
        out_path = args.out_dir / f"{group}__{npz_path.stem}.npz"
        if out_path.exists():
            print(f"[{idx}/{len(jobs)}] Cached {out_path.name}", flush=True)
            continue
        t1 = time.time()
        res = extract_video_kinematics(npz_path, yolo_model, device=device)
        np.savez_compressed(out_path, **res, source_npz=np.array([str(npz_path)]), group=np.array([group]))
        print(f"[{idx}/{len(jobs)}] {out_path.name} ({res['kin_features'].shape[0]} win) in {time.time() - t1:.1f}s", flush=True)

    print(f"Finished {len(jobs)} videos in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

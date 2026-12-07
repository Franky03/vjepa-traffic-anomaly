import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize

from train_mil_vjepa import TemporalMILHead, build_sequence_features


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def window_gt_label(w_start: float, w_end: float, gt_sec: list[list[float]]) -> int:
    for s, e in gt_sec:
        if max(0.0, min(w_end, e) - max(w_start, s)) >= 0.4:
            return 1
    return 0


def compute_kinematics_only_score(kin: np.ndarray) -> np.ndarray:
    rel_speed = kin[:, 0]
    rel_accel = kin[:, 1]
    angle = kin[:, 2]
    wrong_way = kin[:, 3]
    raw = 0.35 * np.maximum(0.0, rel_speed - 1.6) + 0.45 * np.maximum(0.0, rel_accel - 1.1) + 0.35 * angle + 0.9 * wrong_way
    return sigmoid(2.2 * (raw - 0.85)).astype(np.float32)


def compute_zero_shot_score(embs: np.ndarray, tdelta: np.ndarray) -> np.ndarray:
    e = normalize(embs, norm="l2")
    k = max(1, min(2, len(e) // 3))
    base = normalize(e[:k].mean(axis=0, keepdims=True), norm="l2")
    dist = 1.0 - (e @ base.T).squeeze(-1)
    raw = 2.8 * dist + 0.8 * tdelta
    return sigmoid(3.5 * (raw - 0.72)).astype(np.float32)


def compute_hybrid_score(mil_prob: np.ndarray, kin: np.ndarray) -> np.ndarray:
    kin_score = compute_kinematics_only_score(kin)
    roi_energy = np.clip(kin[:, 4], 0.0, 1.0)
    rel_speed = kin[:, 0]
    rel_accel = kin[:, 1]
    has_vehicle_activity = ((rel_speed > 0.20) | (rel_accel > 0.25) | (roi_energy > 0.35)).astype(np.float32)

    confirm = 0.65 + 0.20 * roi_energy + 0.20 * kin_score
    fused = mil_prob * np.clip(confirm, 0.55, 1.05)
    fused = np.where(has_vehicle_activity < 0.5, fused * 0.45, fused)
    return np.clip(fused, 0.0, 1.0).astype(np.float32)


def classify_event_type(mil_prob: float, kin_row: np.ndarray) -> str:
    rel_speed, rel_accel, angle, wrong_way, _, has_moto = [float(v) for v in kin_row]
    if wrong_way >= 0.70 and mil_prob < 0.85:
        return "WRONG-WAY DRIVING"
    if has_moto >= 0.5 and (rel_accel >= 0.85 or mil_prob >= 0.75):
        return "MOTORCYCLE CRASH / COLLISION"
    if rel_accel >= 1.2 or mil_prob >= 0.80:
        return "MOTORCYCLE CRASH / COLLISION"
    if rel_speed >= 2.0 and angle >= 0.35:
        return "FLEEING / EVASIVE DRIVING"
    return "FLEEING / EVASIVE DRIVING"


def evaluate_method(
    name: str,
    records: list[dict],
    score_key: str,
    threshold: float,
) -> dict:
    ucf_y, ucf_s = [], []
    vid_y, vid_s = [], []
    latencies = []
    detected_anoms = 0
    total_anoms = 0

    ucf_norm_alerts = 0
    ucf_norm_hours = 0.0
    street_norm_alerts = 0
    street_norm_hours = 0.0

    for rec in records:
        scores = rec["scores"][score_key]
        wtimes = rec["window_times"]
        dur_hours = float(wtimes[-1, 1]) / 3600.0
        n_alert_events = int(np.sum((scores >= threshold) & np.concatenate([[True], scores[:-1] < threshold])))

        if rec["group"] == "street_hard_normal":
            street_norm_alerts += n_alert_events
            street_norm_hours += dur_hours
            continue

        if rec["group"] == "ucf_normal":
            y_win = np.zeros(len(scores), dtype=np.int64)
            ucf_norm_alerts += n_alert_events
            ucf_norm_hours += dur_hours
        else:
            y_win = np.array(
                [window_gt_label(float(s), float(e), rec["gt_sec"]) for s, e in wtimes],
                dtype=np.int64,
            )
            total_anoms += 1
            if float(scores.max()) >= threshold:
                detected_anoms += 1
                if rec["gt_sec"]:
                    gt_start = rec["gt_sec"][0][0]
                    alert_idxs = np.where(scores >= threshold)[0]
                    post_idxs = [i for i in alert_idxs if float(wtimes[i, 1]) >= gt_start]
                    if post_idxs:
                        first_t = float(wtimes[post_idxs[0], 1])
                        latencies.append(max(0.0, first_t - gt_start))

        ucf_y.append(y_win)
        ucf_s.append(scores)
        vid_y.append(1 if rec["group"] == "ucf_anomaly" else 0)
        vid_s.append(float(scores.max()))

    y_cat = np.concatenate(ucf_y)
    s_cat = np.concatenate(ucf_s)
    return {
        "method": name,
        "threshold": threshold,
        "window_roc_auc": round(float(roc_auc_score(y_cat, s_cat)), 3),
        "window_pr_auc": round(float(average_precision_score(y_cat, s_cat)), 3),
        "video_roc_auc": round(float(roc_auc_score(vid_y, vid_s)), 3),
        "event_recall": round(detected_anoms / max(1, total_anoms), 3),
        "mean_latency_sec": round(float(np.mean(latencies)), 2) if latencies else None,
        "ucf_fp_per_hour": round(ucf_norm_alerts / max(ucf_norm_hours, 1e-6), 1),
        "street_hard_neg_fp_per_hour": round(street_norm_alerts / max(street_norm_hours, 1e-6), 1),
        "street_hard_neg_alerts": street_norm_alerts,
    }


def plot_ablation(results: list[dict], out_path: Path) -> None:
    methods = [r["method"] for r in results]
    win_auc = [r["window_roc_auc"] for r in results]
    vid_auc = [r["video_roc_auc"] for r in results]
    street_fp = [r["street_hard_neg_fp_per_hour"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(methods))
    w = 0.35

    axes[0].bar(x - w / 2, win_auc, w, label="Window ROC-AUC", color="#3498db")
    axes[0].bar(x + w / 2, vid_auc, w, label="Video ROC-AUC", color="#2ecc71")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Ablation: Unseen Test Accuracy (30 UCF-Crime Cameras)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    colors = ["#95a5a6", "#e67e22", "#3498db", "#27ae60"]
    axes[1].bar(x, street_fp, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=15, ha="right", fontsize=8.5)
    axes[1].set_ylabel("False Alarms / hour / camera")
    axes[1].set_title("False Alarms on Busy Urban Streets (Hard Negatives)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kin-dir", type=Path, default=Path("outputs_system/kinematics"))
    parser.add_argument("--manifest", type=Path, default=Path("data_ucf/manifest.json"))
    parser.add_argument("--ckpt", type=Path, default=Path("outputs_ucf/mil_vjepa_head.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_system"))
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    mil_model = TemporalMILHead(in_dim=ckpt["in_dim"])
    mil_model.load_state_dict(ckpt["state_dict"])
    mil_model.eval()

    manifest = json.loads(args.manifest.read_text())
    gt_by_fname = {
        item["filename"]: item["anomaly_frame_intervals"]
        for item in manifest["test_anomaly"]
    }

    records = []
    for kpath in sorted(args.kin_dir.glob("*.npz")):
        kdata = np.load(kpath, allow_pickle=False)
        src_npz = Path(str(kdata["source_npz"][0]))
        group = str(kdata["group"][0])
        kin = kdata["kin_features"]

        vdata = np.load(src_npz, allow_pickle=False)
        embs = vdata["embeddings"]
        tdelta = vdata["temporal_deltas"]
        wtimes = vdata["window_times"]
        src_fps = float(vdata["src_fps"][0]) if "src_fps" in vdata else 30.0
        vp = Path(str(vdata["video_path"][0]))

        seq_feat = build_sequence_features(embs, tdelta)
        with torch.no_grad():
            mil_prob = torch.sigmoid(mil_model(torch.from_numpy(seq_feat))).numpy()

        kin_score = compute_kinematics_only_score(kin)
        zs_score = compute_zero_shot_score(embs, tdelta)
        hyb_score = compute_hybrid_score(mil_prob, kin)

        gt_sec = [[s / src_fps, e / src_fps] for s, e in gt_by_fname[vp.name]] if vp.name in gt_by_fname else []
        peak_idx = int(np.argmax(hyb_score))
        event_type = classify_event_type(float(mil_prob[peak_idx]), kin[peak_idx])

        records.append(
            {
                "id": src_npz.stem,
                "group": group,
                "video_path": str(vp),
                "source_npz": str(src_npz),
                "kin_npz": str(kpath),
                "window_times": wtimes,
                "gt_sec": gt_sec,
                "event_type": event_type,
                "scores": {
                    "kinematics": kin_score,
                    "zero_shot": zs_score,
                    "vjepa_mil": mil_prob,
                    "hybrid": hyb_score,
                },
            }
        )

    methods = [
        ("Kinematics Only (YOLO)", "kinematics", 0.55),
        ("V-JEPA 2 Zero-Shot", "zero_shot", 0.55),
        ("V-JEPA 2 + MIL", "vjepa_mil", 0.50),
        ("Hybrid (V-JEPA+MIL+RoI+Kin.)", "hybrid", 0.50),
    ]
    ablation = [evaluate_method(name, records, key, thr) for name, key, thr in methods]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ablation_results.json").write_text(json.dumps(ablation, indent=2))
    plot_ablation(ablation, args.out_dir / "ablation_chart.png")

    print("\n=== Ablation Benchmark (30 UCF-Crime Test + 4 Busy Street Hard Negatives) ===")
    for row in ablation:
        print(
            f"{row['method']:30s} | WinAUC={row['window_roc_auc']:.3f} | VidAUC={row['video_roc_auc']:.3f} | "
            f"Recall={row['event_recall']:.3f} | Lat={row['mean_latency_sec']}s | "
            f"UCF_FP/h={row['ucf_fp_per_hour']} | Street_FP/h={row['street_hard_neg_fp_per_hour']}"
        )


if __name__ == "__main__":
    main()

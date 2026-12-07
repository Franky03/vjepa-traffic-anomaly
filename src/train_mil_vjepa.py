import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_sequence_features(embeddings: np.ndarray, temporal_deltas: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True) + 1e-8
    e = embeddings / norms
    mean_e = e.mean(axis=0, keepdims=True)
    residual = e - mean_e
    velocity = np.zeros_like(e)
    if len(e) > 1:
        velocity[1:] = e[1:] - e[:-1]
    td = temporal_deltas[:, None].astype(np.float32)
    return np.concatenate([e, residual, velocity, td], axis=-1).astype(np.float32)


def load_split(features_dir: Path, split: str, test_gt_map: dict[str, list[list[int]]]) -> list[dict]:
    records = []
    for label_name, label_id in [("normal", 0), ("anomaly", 1)]:
        folder = features_dir / split / label_name
        if not folder.exists():
            continue
        for npz_path in sorted(folder.glob("*.npz")):
            data = np.load(npz_path, allow_pickle=False)
            embs = data["embeddings"]
            td = data["temporal_deltas"]
            wtimes = data["window_times"]
            src_fps = float(data["src_fps"][0]) if "src_fps" in data else 30.0
            vp = Path(str(data["video_path"][0]))
            feat = build_sequence_features(embs, td)

            gt_sec = []
            if vp.name in test_gt_map:
                gt_sec = [[s / src_fps, e / src_fps] for s, e in test_gt_map[vp.name]]

            records.append(
                {
                    "id": npz_path.stem,
                    "filename": vp.name,
                    "video_path": vp,
                    "label": label_id,
                    "features": feat,
                    "spatial_maps": data["spatial_maps"],
                    "window_times": wtimes,
                    "gt_sec": gt_sec,
                }
            )
    return records


class TemporalMILHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.45) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tconv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h_conv = self.tconv(h.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        h = self.norm2(h + 0.5 * F.gelu(h_conv))
        logits = self.head(h).squeeze(-1)
        return logits


def topk_mean(probs: torch.Tensor, frac: float = 0.15) -> torch.Tensor:
    k = max(1, int(np.ceil(probs.shape[0] * frac)))
    vals, _ = torch.topk(probs, k=k)
    return vals.mean()


def train_mil_model(
    train_records: list[dict],
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> TemporalMILHead:
    seed_everything(seed)
    pos_bags = [r for r in train_records if r["label"] == 1]
    neg_bags = [r for r in train_records if r["label"] == 0]
    in_dim = train_records[0]["features"].shape[-1]

    model = TemporalMILHead(in_dim=in_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(pos_bags)
        random.shuffle(neg_bags)
        n_pairs = min(len(pos_bags), len(neg_bags))
        total_loss = 0.0

        for i in range(n_pairs):
            xa = torch.from_numpy(pos_bags[i]["features"])
            xn = torch.from_numpy(neg_bags[i]["features"])

            la = model(xa)
            ln = model(xn)
            pa = torch.sigmoid(la)
            pn = torch.sigmoid(ln)

            sa = topk_mean(pa, frac=0.20)
            sn = topk_mean(pn, frac=0.20)

            ranking_loss = F.relu(0.85 - sa + sn)
            pos_bag_bce = -torch.log(sa.clamp(min=1e-6))
            neg_all_bce = F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
            neg_hard_bce = -torch.log((1.0 - pn.max()).clamp(min=1e-6))

            sparsity = pa.mean()
            smooth_a = ((pa[1:] - pa[:-1]) ** 2).mean() if pa.shape[0] > 1 else torch.tensor(0.0)
            smooth_n = ((pn[1:] - pn[:-1]) ** 2).mean() if pn.shape[0] > 1 else torch.tensor(0.0)

            loss = (
                1.0 * ranking_loss
                + 0.7 * pos_bag_bce
                + 1.4 * neg_all_bce
                + 0.8 * neg_hard_bce
                + 0.12 * sparsity
                + 0.08 * (smooth_a + smooth_n)
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        if epoch in {1, 10, 20, 30, epochs}:
            print(f"Epoch {epoch:02d}/{epochs} | loss={total_loss / max(1, n_pairs):.4f}", flush=True)

    model.eval()
    return model


def window_gt_label(w_start: float, w_end: float, gt_sec: list[list[float]]) -> int:
    for s, e in gt_sec:
        if max(0.0, min(w_end, e) - max(w_start, s)) >= 0.4:
            return 1
    return 0


def evaluate_test_set(
    model: TemporalMILHead,
    test_records: list[dict],
    threshold: float,
) -> tuple[dict, dict[str, np.ndarray]]:
    all_y = []
    all_p = []
    norm_only_p = []
    norm_total_sec = 0.0
    norm_fp_windows = 0
    anom_detected = 0
    anom_total = 0

    vid_y = []
    vid_max_p = []
    per_video = []
    preds_by_id = {}

    with torch.no_grad():
        for rec in test_records:
            x = torch.from_numpy(rec["features"])
            probs = torch.sigmoid(model(x)).numpy()
            preds_by_id[rec["id"]] = probs

            if rec["label"] == 0:
                y_win = np.zeros(len(probs), dtype=np.int64)
                norm_only_p.append(probs)
                norm_fp_windows += int((probs >= threshold).sum())
                norm_total_sec += float(rec["window_times"][-1, 1])
            else:
                y_win = np.array(
                    [window_gt_label(float(s), float(e), rec["gt_sec"]) for s, e in rec["window_times"]],
                    dtype=np.int64,
                )
                anom_total += 1
                if float(probs.max()) >= threshold:
                    anom_detected += 1

            all_y.append(y_win)
            all_p.append(probs)
            vid_y.append(rec["label"])
            vid_max_p.append(float(probs.max()))

            v_auc = float(roc_auc_score(y_win, probs)) if len(np.unique(y_win)) == 2 else None
            per_video.append(
                {
                    "id": rec["id"],
                    "label": "anomaly" if rec["label"] == 1 else "normal",
                    "max_prob": round(float(probs.max()), 3),
                    "mean_prob": round(float(probs.mean()), 3),
                    "windows_above_thr": int((probs >= threshold).sum()),
                    "total_windows": int(len(probs)),
                    "window_roc_auc": round(v_auc, 3) if v_auc is not None else None,
                    "gt_sec": [[round(s, 1), round(e, 1)] for s, e in rec["gt_sec"]],
                }
            )

    y_cat = np.concatenate(all_y)
    p_cat = np.concatenate(all_p)
    norm_p_cat = np.concatenate(norm_only_p) if norm_only_p else np.array([0.0])

    metrics = {
        "fixed_threshold": threshold,
        "test_videos": len(test_records),
        "global_window_roc_auc": round(float(roc_auc_score(y_cat, p_cat)), 3),
        "global_window_pr_auc": round(float(average_precision_score(y_cat, p_cat)), 3),
        "video_level_roc_auc": round(float(roc_auc_score(vid_y, vid_max_p)), 3),
        "video_level_pr_auc": round(float(average_precision_score(vid_y, vid_max_p)), 3),
        "anomaly_video_recall_at_thr": round(anom_detected / max(1, anom_total), 3),
        "normal_window_fpr_at_thr": round(float((norm_p_cat >= threshold).mean()), 3),
        "normal_fp_windows": norm_fp_windows,
        "normal_total_minutes": round(norm_total_sec / 60.0, 2),
        "normal_fp_per_minute": round(norm_fp_windows / max(norm_total_sec / 60.0, 1e-6), 2),
        "per_video": per_video,
    }
    return metrics, preds_by_id


def plot_test_timelines(
    test_records: list[dict],
    preds_by_id: dict[str, np.ndarray],
    threshold: float,
    out_path: Path,
) -> None:
    anoms = [r for r in test_records if r["label"] == 1 and r["gt_sec"]]
    anoms.sort(key=lambda r: float(preds_by_id[r["id"]].max()), reverse=True)
    norms = [r for r in test_records if r["label"] == 0]
    norms.sort(key=lambda r: float(preds_by_id[r["id"]].max()), reverse=True)
    selected = anoms[:4] + norms[:3]

    fig, axes = plt.subplots(len(selected), 1, figsize=(11, 2.2 * len(selected)))
    for ax, rec in zip(axes, selected):
        times = rec["window_times"].mean(axis=1)
        probs = preds_by_id[rec["id"]]
        for s, e in rec["gt_sec"]:
            ax.axvspan(s, e, color="#e74c3c", alpha=0.22, label="Ground Truth Anomaly")
        ax.axhline(threshold, color="gray", ls="--", lw=1.2, label=f"Fixed Threshold ({threshold})")
        color = "#c0392b" if rec["label"] == 1 else "#27ae60"
        ax.plot(times, probs, color=color, lw=2.2, label="V-JEPA 2 + MIL Probability")
        tag = "TEST ANOMALY" if rec["label"] == 1 else "TEST NORMAL (100% normal)"
        ax.set_title(f"[{tag}] {rec['id']} (max={probs.max():.2f})", fontsize=10)
        ax.set_ylim(-0.04, 1.06)
        ax.set_ylabel("Prob.")
        ax.grid(alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Video time (s)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, default=Path("outputs_ucf/features"))
    parser.add_argument("--manifest", type=Path, default=Path("data_ucf/manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_ucf"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    test_gt_map = {
        item["filename"]: item["anomaly_frame_intervals"]
        for item in manifest["test_anomaly"]
    }

    train_records = load_split(args.features_dir, "train", {})
    test_records = load_split(args.features_dir, "test", test_gt_map)
    print(f"Loaded train={len(train_records)} videos, test={len(test_records)} videos", flush=True)

    model = train_mil_model(
        train_records=train_records,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=2e-2,
        seed=42,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "in_dim": train_records[0]["features"].shape[-1]},
        args.out_dir / "mil_vjepa_head.pt",
    )

    metrics, preds_by_id = evaluate_test_set(model, test_records, threshold=args.threshold)
    (args.out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_test_timelines(test_records, preds_by_id, args.threshold, args.out_dir / "test_timelines.png")

    print("\n=== Supervised MIL + V-JEPA 2 (Unseen Test Set, Fixed Threshold) ===")
    print(f"Fixed Threshold:             {metrics['fixed_threshold']}")
    print(f"Global Window ROC-AUC:       {metrics['global_window_roc_auc']}")
    print(f"Global Window PR-AUC:        {metrics['global_window_pr_auc']}")
    print(f"Video-Level ROC-AUC:         {metrics['video_level_roc_auc']}")
    print(f"Anomaly Video Recall @ thr:  {metrics['anomaly_video_recall_at_thr']}")
    print(f"Normal Window FPR @ thr:     {metrics['normal_window_fpr_at_thr']} ({metrics['normal_fp_windows']} FPs in {metrics['normal_total_minutes']} min)")


if __name__ == "__main__":
    main()

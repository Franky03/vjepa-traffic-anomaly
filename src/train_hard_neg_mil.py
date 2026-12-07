import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from run_ablation import compute_hybrid_score
from train_mil_vjepa import TemporalMILHead, build_sequence_features, load_split, seed_everything, topk_mean


def load_street_hard_negatives(street_dir: Path, kin_dir: Path) -> list[dict]:
    records = []
    for npz_path in sorted(street_dir.glob("normal__*.npz")):
        data = np.load(npz_path, allow_pickle=False)
        embs = data["embeddings"]
        td = data["temporal_deltas"]
        wtimes = data["window_times"]
        vp = Path(str(data["video_path"][0]))
        kpath = kin_dir / f"street_hard_normal__{npz_path.stem}.npz"
        kin = np.load(kpath, allow_pickle=False)["kin_features"] if kpath.exists() else np.zeros((len(embs), 6), dtype=np.float32)
        records.append(
            {
                "id": npz_path.stem,
                "filename": vp.name,
                "video_path": vp,
                "label": 0,
                "group": "street_hard_normal",
                "features": build_sequence_features(embs, td),
                "spatial_maps": data["spatial_maps"],
                "window_times": wtimes,
                "gt_sec": [],
                "kin": kin,
            }
        )
    return records


def attach_kinematics(records: list[dict], kin_dir: Path) -> None:
    for rec in records:
        prefix = "ucf_anomaly" if rec["label"] == 1 else "ucf_normal"
        kpath = kin_dir / f"{prefix}__{rec['id']}.npz"
        if kpath.exists():
            rec["kin"] = np.load(kpath, allow_pickle=False)["kin_features"]
        else:
            rec["kin"] = np.zeros((len(rec["window_times"]), 6), dtype=np.float32)


def train_mil_with_hard_negatives(
    train_records: list[dict],
    street_hard_negs: list[dict],
    epochs: int = 45,
    lr: float = 3e-4,
    weight_decay: float = 2e-2,
    seed: int = 42,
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

            if street_hard_negs and (i % 3 == 0):
                sh = street_hard_negs[(i // 3) % len(street_hard_negs)]
                xh = torch.from_numpy(sh["features"])
                lh = model(xh)
                ph = torch.sigmoid(lh)
                hn_all = F.binary_cross_entropy_with_logits(lh, torch.zeros_like(lh))
                hn_max = -torch.log((1.0 - ph.max()).clamp(min=1e-6))
                loss = loss + 0.35 * hn_all + 0.25 * hn_max

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()

    model.eval()
    return model


def apply_persistence(scores: np.ndarray, threshold: float, min_consecutive: int) -> np.ndarray:
    raw = (scores >= threshold).astype(np.int64)
    if min_consecutive <= 1 or len(raw) < min_consecutive:
        return raw
    confirmed = np.zeros_like(raw)
    run = 0
    for i, val in enumerate(raw):
        if val == 1:
            run += 1
            if run >= min_consecutive:
                confirmed[i] = 1
        else:
            run = 0
    return confirmed


def count_alert_episodes(binary_alerts: np.ndarray) -> int:
    if len(binary_alerts) == 0:
        return 0
    return int(np.sum((binary_alerts == 1) & np.concatenate([[True], binary_alerts[:-1] == 0])))


def f_beta(precision: float, recall: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    return (1.0 + b2) * precision * recall / denom if denom > 1e-8 else 0.0


def evaluate_config(
    name: str,
    ucf_test: list[dict],
    ucf_scores: dict[str, np.ndarray],
    street_test: list[dict],
    street_scores: dict[str, np.ndarray],
    threshold: float,
    min_consecutive: int,
) -> dict:
    tp_vid = 0
    fp_vid = 0
    fn_vid = 0
    ucf_fp_episodes = 0
    ucf_norm_hours = 0.0
    street_fp_episodes = 0
    street_hours = 0.0
    latencies = []

    all_y_win = []
    all_s_win = []
    vid_y = []
    vid_s = []

    for rec in ucf_test:
        s = ucf_scores[rec["id"]]
        alerts = apply_persistence(s, threshold, min_consecutive)
        triggered = int(alerts.sum() > 0)
        wtimes = rec["window_times"]

        if rec["label"] == 1:
            if triggered:
                tp_vid += 1
                if rec["gt_sec"]:
                    gt_start = rec["gt_sec"][0][0]
                    a_idxs = np.where(alerts == 1)[0]
                    post = [i for i in a_idxs if float(wtimes[i, 1]) >= gt_start]
                    if post:
                        latencies.append(max(0.0, float(wtimes[post[0], 1]) - gt_start))
            else:
                fn_vid += 1
            y_win = np.array(
                [
                    1 if any(max(0.0, min(float(e), ge) - max(float(st), gs)) >= 0.4 for gs, ge in rec["gt_sec"]) else 0
                    for st, e in wtimes
                ],
                dtype=np.int64,
            )
        else:
            if triggered:
                fp_vid += 1
            ucf_fp_episodes += count_alert_episodes(alerts)
            ucf_norm_hours += float(wtimes[-1, 1]) / 3600.0
            y_win = np.zeros(len(s), dtype=np.int64)

        all_y_win.append(y_win)
        all_s_win.append(s)
        vid_y.append(rec["label"])
        vid_s.append(float(s.max()))

    for rec in street_test:
        s = street_scores[rec["id"]]
        alerts = apply_persistence(s, threshold, min_consecutive)
        if int(alerts.sum() > 0):
            fp_vid += 1
        street_fp_episodes += count_alert_episodes(alerts)
        street_hours += float(rec["window_times"][-1, 1]) / 3600.0

    precision = tp_vid / max(1, tp_vid + fp_vid)
    recall = tp_vid / max(1, tp_vid + fn_vid)

    return {
        "config": name,
        "threshold": threshold,
        "min_consecutive": min_consecutive,
        "event_precision_all": round(precision, 3),
        "event_recall": round(recall, 3),
        "f1_score": round(f_beta(precision, recall, 1.0), 3),
        "f05_score": round(f_beta(precision, recall, 0.5), 3),
        "window_roc_auc": round(float(roc_auc_score(np.concatenate(all_y_win), np.concatenate(all_s_win))), 3),
        "video_roc_auc": round(float(roc_auc_score(vid_y, vid_s)), 3),
        "mean_latency_sec": round(float(np.mean(latencies)), 2) if latencies else None,
        "ucf_fp_per_hour": round(ucf_fp_episodes / max(ucf_norm_hours, 1e-6), 1),
        "street_fp_episodes": street_fp_episodes,
        "street_fp_per_hour": round(street_fp_episodes / max(street_hours, 1e-6), 1),
    }


def predict_hybrid(model: TemporalMILHead, rec: dict) -> np.ndarray:
    with torch.no_grad():
        mil_p = torch.sigmoid(model(torch.from_numpy(rec["features"]))).numpy()
    return compute_hybrid_score(mil_p, rec["kin"])


def plot_precision_recall_upgrade(rows: list[dict], out_path: Path) -> None:
    labels = [r["config"] for r in rows]
    prec = [r["event_precision_all"] for r in rows]
    rec = [r["event_recall"] for r in rows]
    f05 = [r["f05_score"] for r in rows]
    sfp = [r["street_fp_per_hour"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    x = np.arange(len(labels))
    w = 0.25

    axes[0].bar(x - w, prec, w, label="Precision (incl. streets)", color="#2ecc71")
    axes[0].bar(x, rec, w, label="Recall (anomalies)", color="#3498db")
    axes[0].bar(x + w, f05, w, label="F0.5 (Precision-focused)", color="#9b59b6")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Precision vs Recall vs F0.5 (Unseen Test Set)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, sfp, color=["#e74c3c", "#f39c12", "#27ae60"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
    axes[1].set_ylabel("False Alarms / hour / camera")
    axes[1].set_title("False Alarms on Busy Urban Streets (Out-of-Sample)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, default=Path("outputs_ucf/features"))
    parser.add_argument("--street-dir", type=Path, default=Path("outputs_clean/features"))
    parser.add_argument("--kin-dir", type=Path, default=Path("outputs_system/kinematics"))
    parser.add_argument("--manifest", type=Path, default=Path("data_ucf/manifest.json"))
    parser.add_argument("--baseline-ckpt", type=Path, default=Path("outputs_ucf/mil_vjepa_head.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_system"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    test_gt_map = {item["filename"]: item["anomaly_frame_intervals"] for item in manifest["test_anomaly"]}

    train_records = load_split(args.features_dir, "train", {})
    ucf_test = load_split(args.features_dir, "test", test_gt_map)
    attach_kinematics(ucf_test, args.kin_dir)
    street_records = load_street_hard_negatives(args.street_dir, args.kin_dir)

    ckpt = torch.load(args.baseline_ckpt, map_location="cpu", weights_only=True)
    base_model = TemporalMILHead(in_dim=ckpt["in_dim"])
    base_model.load_state_dict(ckpt["state_dict"])
    base_model.eval()

    base_ucf_scores = {r["id"]: predict_hybrid(base_model, r) for r in ucf_test}
    base_street_scores = {r["id"]: predict_hybrid(base_model, r) for r in street_records}

    loocv_street_scores = {}
    fold_ucf_scores = []
    for holdout_idx in range(len(street_records)):
        train_street = [r for i, r in enumerate(street_records) if i != holdout_idx]
        test_street = street_records[holdout_idx]
        m = train_mil_with_hard_negatives(train_records, train_street, epochs=32, seed=42 + holdout_idx)
        loocv_street_scores[test_street["id"]] = predict_hybrid(m, test_street)
        fold_ucf_scores.append({r["id"]: predict_hybrid(m, r) for r in ucf_test})
        print(f"LOOCV fold {holdout_idx + 1}/{len(street_records)} done (holdout={test_street['id']}, max={loocv_street_scores[test_street['id']].max():.3f})", flush=True)

    hn_ucf_scores = {
        r["id"]: np.mean([fs[r["id"]] for fs in fold_ucf_scores], axis=0)
        for r in ucf_test
    }

    final_model = train_mil_with_hard_negatives(train_records, street_records, epochs=32, seed=42)
    torch.save(
        {"state_dict": final_model.state_dict(), "in_dim": train_records[0]["features"].shape[-1]},
        args.out_dir / "mil_vjepa_hardened.pt",
    )

    rows = [
        evaluate_config(
            "1. Hybrid Baseline (1 win.)",
            ucf_test,
            base_ucf_scores,
            street_records,
            base_street_scores,
            threshold=0.50,
            min_consecutive=1,
        ),
        evaluate_config(
            "2. + Street Hard Neg. (1 win.)",
            ucf_test,
            hn_ucf_scores,
            street_records,
            loocv_street_scores,
            threshold=0.50,
            min_consecutive=1,
        ),
        evaluate_config(
            "3. + Street Hard Neg. + 2 win.",
            ucf_test,
            hn_ucf_scores,
            street_records,
            loocv_street_scores,
            threshold=0.50,
            min_consecutive=2,
        ),
    ]

    (args.out_dir / "precision_upgrade.json").write_text(json.dumps(rows, indent=2))
    plot_precision_recall_upgrade(rows, args.out_dir / "precision_upgrade_chart.png")

    print("\n=== Precision & False-Alarm Hardening (Leak-Free LOOCV on Busy Streets) ===")
    for r in rows:
        print(
            f"{r['config']:36s} | Prec={r['event_precision_all']:.3f} | Rec={r['event_recall']:.3f} | "
            f"F0.5={r['f05_score']:.3f} | WinAUC={r['window_roc_auc']:.3f} | Lat={r['mean_latency_sec']}s | "
            f"UCF_FP/h={r['ucf_fp_per_hour']} | Street_FP/h={r['street_fp_per_hour']} ({r['street_fp_episodes']} FPs)"
        )


if __name__ == "__main__":
    main()

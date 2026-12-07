import argparse
import html
import json
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from run_ablation import classify_event_type, compute_hybrid_score
from train_mil_vjepa import TemporalMILHead, build_sequence_features


VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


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


def transcode_h264(src_mp4: Path, dst_mp4: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_mp4),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "23",
        str(dst_mp4),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    src_mp4.unlink(missing_ok=True)


def render_evidence_clip_and_zoom(
    kpath: Path,
    mil_model: TemporalMILHead,
    yolo_model: YOLO,
    gt_by_fname: dict,
    assets_dir: Path,
    threshold: float,
    device: str,
) -> dict:
    kdata = np.load(kpath, allow_pickle=False)
    src_npz = Path(str(kdata["source_npz"][0]))
    group = str(kdata["group"][0])
    kin = kdata["kin_features"]

    vdata = np.load(src_npz, allow_pickle=False)
    video_path = Path(str(vdata["video_path"][0]))
    embs = vdata["embeddings"]
    tdelta = vdata["temporal_deltas"]
    smaps = vdata["spatial_maps"]
    wtimes = vdata["window_times"]
    src_fps = float(vdata["src_fps"][0]) if "src_fps" in vdata else 30.0

    seq_feat = build_sequence_features(embs, tdelta)
    with torch.no_grad():
        mil_prob = torch.sigmoid(mil_model(torch.from_numpy(seq_feat))).numpy()

    hyb_prob = compute_hybrid_score(mil_prob, kin)
    peak_idx = int(np.argmax(hyb_prob))
    peak_score = float(hyb_prob[peak_idx])
    peak_t = float(wtimes[peak_idx].mean())
    triggered = peak_score >= threshold
    event_type = classify_event_type(float(mil_prob[peak_idx]), kin[peak_idx]) if triggered else "NORMAL FLOW"

    clip_start = max(0.0, peak_t - 5.0) if triggered else 0.0
    clip_end = min(float(wtimes[-1, 1]), clip_start + 10.5)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or src_fps
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = max(1.0, 960.0 / max(src_w, 1))
    width = int(round(src_w * scale))
    height = int(round(src_h * scale))

    raw_out = assets_dir / f"{src_npz.stem}.raw.mp4"
    final_out = assets_dir / f"{src_npz.stem}.mp4"
    zoom_out = assets_dir / f"{src_npz.stem}_zoom.jpg"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    tracks_history: dict[int, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=16))
    centers = wtimes.mean(axis=1)
    yolo_model.predictor = None

    best_zoom_score = -1.0
    best_zoom_img = None
    best_vehicle_cls = "veiculo"
    frame_idx = 0

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break
        cur_t = frame_idx / fps
        if cur_t > clip_end + 0.2:
            break
        if cur_t < clip_start - 0.1:
            frame_idx += 1
            continue

        frame = cv2.resize(raw_frame, (width, height), interpolation=cv2.INTER_CUBIC) if scale > 1.0 else raw_frame.copy()
        clean_frame = frame.copy()
        w_idx = int(np.argmin(np.abs(centers - cur_t)))
        prob = float(hyb_prob[w_idx])
        is_alert = prob >= threshold
        smap_norm = normalize_01(smaps[w_idx])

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

        detections = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            ids_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.arange(len(xyxy_arr)) * -1 - 1

            for xyxy, cls_id, tid in zip(xyxy_arr, cls_arr, ids_arr):
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                speed_px = 0.0
                if tid >= 0:
                    hist = tracks_history[int(tid)]
                    if len(hist) >= 3:
                        px, py = hist[-3]
                        speed_px = float(np.hypot(cx - px, cy - py)) / 3.0
                    hist.append((cx, cy))
                energy = box_roi_energy(smap_norm, (x1, y1, x2, y2), width, height)
                detections.append(
                    {
                        "xyxy": (int(x1), int(y1), int(x2), int(y2)),
                        "cls_name": VEHICLE_CLASSES.get(int(cls_id), "veiculo"),
                        "tid": int(tid),
                        "energy": energy,
                        "speed": speed_px,
                    }
                )

        moving_e = [d["energy"] for d in detections if d["speed"] >= 1.5]
        max_e = max(moving_e, default=max((d["energy"] for d in detections), default=0.0))

        for det in detections:
            is_moving = det["speed"] >= 1.5 or det["tid"] < 0
            is_suspect = is_alert and is_moving and det["energy"] >= max(0.35, 0.72 * max_e)
            color = (30, 30, 240) if is_suspect else (50, 205, 80)
            x1, y1, x2, y2 = det["xyxy"]

            if det["tid"] >= 0 and len(tracks_history[det["tid"]]) >= 2:
                pts = [(int(px), int(py)) for px, py in tracks_history[det["tid"]]]
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], color, 2 if is_suspect else 1, cv2.LINE_AA)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_suspect else 2)
            label = f"{'ALERT ' if is_suspect else ''}{det['cls_name']} #{det['tid']}" if det["tid"] >= 0 else det["cls_name"]
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            ly = max(th + 8, y1)
            cv2.rectangle(frame, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
            cv2.putText(frame, label, (x1 + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

            if is_suspect:
                zscore = prob * (det["energy"] + 0.2 * min(det["speed"], 10.0))
                if zscore > best_zoom_score:
                    best_zoom_score = zscore
                    best_vehicle_cls = det["cls_name"]
                    pad = int(0.35 * max(x2 - x1, y2 - y1)) + 20
                    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                    cx2, cy2 = min(width, x2 + pad), min(height, y2 + pad)
                    crop = clean_frame[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        best_zoom_img = cv2.resize(crop, (360, 240), interpolation=cv2.INTER_CUBIC)

        if best_zoom_img is None and abs(cur_t - peak_t) < 0.25:
            best_zoom_img = cv2.resize(clean_frame, (360, 240), interpolation=cv2.INTER_CUBIC)

        top_color = (30, 30, 235) if is_alert else (50, 195, 75)
        cv2.rectangle(frame, (0, 0), (width, 46), (14, 14, 14), -1)
        status = event_type if is_alert else "NORMAL FLOW"
        cv2.putText(
            frame,
            f"V-JEPA 2 HYBRID | {status} | Prob: {prob:.2f} | t={cur_t:.1f}s",
            (14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            top_color,
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    transcode_h264(raw_out, final_out)

    if best_zoom_img is not None:
        cv2.imwrite(str(zoom_out), best_zoom_img)

    gt_sec = [[round(s / src_fps, 1), round(e / src_fps, 1)] for s, e in gt_by_fname[video_path.name]] if video_path.name in gt_by_fname else []
    latency = None
    if triggered and gt_sec:
        gt_start = gt_sec[0][0]
        alert_idxs = np.where(hyb_prob >= threshold)[0]
        post_idxs = [i for i in alert_idxs if float(wtimes[i, 1]) >= gt_start]
        if post_idxs:
            latency = round(max(0.0, float(wtimes[post_idxs[0], 1]) - gt_start), 2)

    return {
        "id": src_npz.stem,
        "group": group,
        "triggered": triggered,
        "event_type": event_type,
        "vehicle_class": best_vehicle_cls if triggered else "—",
        "peak_score": round(peak_score, 3),
        "peak_time_sec": round(peak_t, 1),
        "latency_sec": latency,
        "gt_sec": gt_sec,
        "clip_rel": f"assets/{final_out.name}",
        "zoom_rel": f"assets/{zoom_out.name}",
    }


def write_dashboard_html(ablation: list[dict], alerts: list[dict], out_dir: Path) -> None:
    best = ablation[-1]
    rows_html = []
    for row in ablation:
        hl = " class='highlight'" if row["method"] == best["method"] else ""
        lat_str = f"{row['mean_latency_sec']}s" if row["mean_latency_sec"] is not None else "—"
        rows_html.append(
            f"<tr{hl}>"
            f"<td>{html.escape(row['method'])}</td>"
            f"<td>{row['window_roc_auc']:.3f}</td>"
            f"<td>{row['video_roc_auc']:.3f}</td>"
            f"<td>{row['event_recall']*100:.1f}%</td>"
            f"<td>{lat_str}</td>"
            f"<td>{row['ucf_fp_per_hour']}</td>"
            f"<td>{row['street_hard_neg_fp_per_hour']}</td>"
            f"</tr>"
        )

    cards_html = []
    for a in alerts:
        badge_cls = "badge-alert" if a["triggered"] else "badge-ok"
        if a["event_type"] == "WRONG-WAY DRIVING":
            badge_cls = "badge-warn"
        lat_txt = f"{a['latency_sec']}s" if a["latency_sec"] is not None else "—"
        gt_txt = f"{a['gt_sec']}" if a["gt_sec"] else "100% Normal"
        cards_html.append(
            f"""
            <div class="alert-card">
              <div class="alert-header">
                <span class="badge {badge_cls}">{html.escape(a['event_type'])}</span>
                <span class="cam-id">{html.escape(a['id'])}</span>
                <span class="score-pill">Prob. {a['peak_score']:.2f}</span>
              </div>
              <div class="media-grid">
                <video controls preload="metadata" src="{html.escape(a['clip_rel'])}"></video>
                <div class="zoom-box">
                  <img src="{html.escape(a['zoom_rel'])}" alt="Vehicle zoom" />
                  <div class="meta-list">
                    <div><b>Target vehicle:</b> {html.escape(a['vehicle_class'])}</div>
                    <div><b>Peak timestamp:</b> t = {a['peak_time_sec']}s</div>
                    <div><b>Latency vs GT:</b> {lat_txt}</div>
                    <div><b>Ground Truth:</b> {html.escape(gt_txt)}</div>
                  </div>
                </div>
              </div>
            </div>
            """
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>V-JEPA 2 — Traffic Anomaly Monitoring Center</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0d1117; color: #e6edf3; padding: 28px; }}
    .container {{ max-width: 1220px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 26px; }}
    .subtitle {{ color: #8b949e; margin-bottom: 24px; font-size: 14px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 26px; }}
    .kpi {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; }}
    .kpi .label {{ color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }}
    .kpi .value {{ font-size: 28px; font-weight: 700; margin-top: 6px; color: #58a6ff; }}
    .kpi .value.green {{ color: #3fb950; }}
    .section {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; margin-bottom: 24px; }}
    h2 {{ margin: 0 0 14px; font-size: 18px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #21262d; text-align: left; }}
    th {{ color: #8b949e; font-weight: 600; }}
    tr.highlight {{ background: rgba(46, 160, 67, 0.14); font-weight: 600; }}
    .chart-img {{ width: 100%; border-radius: 8px; margin-top: 16px; border: 1px solid #30363d; }}
    .alerts-grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; }}
    .alert-card {{ background: #0d1117; border: 1px solid #30363d; border-radius: 10px; padding: 16px; }}
    .alert-header {{ display: flex; align-items: center; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }}
    .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
    .badge-alert {{ background: #da3633; color: #fff; }}
    .badge-warn {{ background: #d29922; color: #000; }}
    .badge-ok {{ background: #238636; color: #fff; }}
    .cam-id {{ font-family: monospace; color: #c9d1d9; }}
    .score-pill {{ margin-left: auto; background: #21262d; padding: 4px 10px; border-radius: 6px; font-size: 13px; }}
    .media-grid {{ display: grid; grid-template-columns: 2fr 1fr; gap: 14px; align-items: start; }}
    video {{ width: 100%; border-radius: 8px; background: #000; }}
    .zoom-box img {{ width: 100%; border-radius: 8px; border: 1px solid #30363d; }}
    .meta-list {{ margin-top: 10px; font-size: 13px; line-height: 1.7; color: #c9d1d9; }}
    @media (max-width: 860px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} .media-grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="container">
    <h1>V-JEPA 2 — Traffic Anomaly Monitoring Center</h1>
    <div class="subtitle">Frozen <code>facebook/vjepa2-vitg-fpc64-384</code> backbone + Temporal MIL Head + YOLO11/ByteTrack RoI &amp; Kinematics · Fixed Global Threshold = 0.50</div>

    <div class="kpi-grid">
      <div class="kpi"><div class="label">Video ROC-AUC (Test)</div><div class="value green">{best['video_roc_auc']:.3f}</div></div>
      <div class="kpi"><div class="label">Window ROC-AUC (Test)</div><div class="value">{best['window_roc_auc']:.3f}</div></div>
      <div class="kpi"><div class="label">Mean Alert Latency</div><div class="value">{best['mean_latency_sec']}s</div></div>
      <div class="kpi"><div class="label">False Alarms / Hour (UCF Normal)</div><div class="value green">{best['ucf_fp_per_hour']}</div></div>
    </div>

    <div class="section">
      <h2>Ablation Benchmark (30 Unseen UCF-Crime Test Cameras + 4 Busy Street Hard Negatives)</h2>
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>Window ROC-AUC</th>
            <th>Video ROC-AUC</th>
            <th>Event Recall</th>
            <th>Mean Latency</th>
            <th>FP/h (UCF Normal)</th>
            <th>FP/h (Busy Streets)</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
      <img class="chart-img" src="assets/ablation_chart.png" alt="Ablation Chart" />
    </div>

    <div class="section">
      <h2>Actionable Alert Feed &amp; 10s Evidence Clips</h2>
      <div class="alerts-grid">
        {''.join(cards_html)}
      </div>
    </div>
  </div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(page)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kin-dir", type=Path, default=Path("outputs_system/kinematics"))
    parser.add_argument("--ablation-json", type=Path, default=Path("outputs_system/ablation_results.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data_ucf/manifest.json"))
    parser.add_argument("--ckpt", type=Path, default=Path("outputs_ucf/mil_vjepa_head.pt"))
    parser.add_argument("--dashboard-dir", type=Path, default=Path("outputs_system/dashboard"))
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    assets_dir = args.dashboard_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    chart_src = Path("outputs_system/ablation_chart.png")
    if chart_src.exists():
        (assets_dir / "ablation_chart.png").write_bytes(chart_src.read_bytes())

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    mil_model = TemporalMILHead(in_dim=ckpt["in_dim"])
    mil_model.load_state_dict(ckpt["state_dict"])
    mil_model.eval()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    yolo_model = YOLO("yolo11s.pt")
    manifest = json.loads(args.manifest.read_text())
    gt_by_fname = {item["filename"]: item["anomaly_frame_intervals"] for item in manifest["test_anomaly"]}
    ablation = json.loads(args.ablation_json.read_text())

    showcase_files = [
        "ucf_anomaly__RoadAccidents133_x264.npz",
        "ucf_anomaly__RoadAccidents022_x264.npz",
        "ucf_anomaly__RoadAccidents010_x264.npz",
        "ucf_anomaly__RoadAccidents125_x264.npz",
        "ucf_normal__Normal_Videos_006_x264.npz",
        "street_hard_normal__normal__normal_01_eO19UTm93GQ.npz",
    ]

    alerts = []
    for fname in showcase_files:
        kpath = args.kin_dir / fname
        if not kpath.exists():
            print(f"Skipping missing {kpath}")
            continue
        print(f"Generating alert & evidence clip for {fname}...", flush=True)
        info = render_evidence_clip_and_zoom(
            kpath=kpath,
            mil_model=mil_model,
            yolo_model=yolo_model,
            gt_by_fname=gt_by_fname,
            assets_dir=assets_dir,
            threshold=args.threshold,
            device=device,
        )
        alerts.append(info)
        print(f"  -> {info['event_type']} (prob={info['peak_score']}, lat={info['latency_sec']}s)", flush=True)

    (args.dashboard_dir / "alerts.json").write_text(json.dumps(alerts, indent=2))
    write_dashboard_html(ablation, alerts, args.dashboard_dir)
    print(f"\nDashboard ready -> {args.dashboard_dir / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()

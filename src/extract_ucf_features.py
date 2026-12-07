import argparse
import json
import time
from pathlib import Path

import av
import numpy as np
import torch
from transformers import AutoModel, AutoVideoProcessor


def load_video_frames_at_fps(video_path: Path, target_fps: float, max_seconds: float) -> tuple[np.ndarray, float, float]:
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    src_fps = float(stream.average_rate) if stream.average_rate else 30.0
    step = max(1, int(round(src_fps / target_fps)))
    effective_fps = src_fps / step
    max_frames = int(round(max_seconds * effective_fps))

    frames = []
    for idx, frame in enumerate(container.decode(video=0)):
        if idx % step == 0:
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) >= max_frames:
                break
    container.close()

    if not frames:
        raise ValueError(f"No frames decoded from {video_path}")
    return np.stack(frames, axis=0), effective_fps, src_fps


def build_windows(num_total_frames: int, window_frames: int, stride_frames: int) -> list[tuple[int, int]]:
    if num_total_frames <= window_frames:
        return [(0, num_total_frames)]
    windows = []
    start = 0
    while start + window_frames <= num_total_frames:
        windows.append((start, start + window_frames))
        start += stride_frames
    if windows[-1][1] < num_total_frames:
        windows.append((num_total_frames - window_frames, num_total_frames))
    return windows


def resample_clip(frames: np.ndarray, target_len: int) -> np.ndarray:
    if len(frames) == target_len:
        return frames
    indices = np.linspace(0, len(frames) - 1, target_len).round().astype(int)
    return frames[indices]


def extract_video_batched(
    model: AutoModel,
    processor: AutoVideoProcessor,
    video_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    target_fps: float,
    window_frames: int,
    stride_frames: int,
    max_seconds: float,
    batch_size: int,
) -> dict[str, np.ndarray]:
    frames, eff_fps, src_fps = load_video_frames_at_fps(video_path, target_fps=target_fps, max_seconds=max_seconds)
    windows = build_windows(len(frames), window_frames=window_frames, stride_frames=stride_frames)

    patch_size = int(getattr(model.config, "patch_size", 16))
    crop_size = int(getattr(model.config, "crop_size", 384))
    tubelet_size = int(getattr(model.config, "tubelet_size", 2))
    grid_h = crop_size // patch_size
    grid_w = crop_size // patch_size
    grid_t = window_frames // tubelet_size
    expected_tokens = grid_t * grid_h * grid_w

    window_embeddings = []
    window_spatial_maps = []
    window_temporal_deltas = []
    window_times = []

    for b_start in range(0, len(windows), batch_size):
        batch_wins = windows[b_start : b_start + batch_size]
        batch_clips = []
        for s, e in batch_wins:
            clip = resample_clip(frames[s:e], window_frames)
            batch_clips.append(np.transpose(clip, (0, 3, 1, 2)))
            window_times.append([s / eff_fps, e / eff_fps])

        inputs = processor(batch_clips, return_tensors="pt")
        inputs = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}

        with torch.no_grad():
            tokens = model.get_vision_features(**inputs).float().cpu()

        for i in range(tokens.shape[0]):
            seq = tokens[i]
            window_embeddings.append(seq.mean(dim=0).numpy())
            if seq.shape[0] == expected_tokens:
                grid = seq.view(grid_t, grid_h, grid_w, -1)
                norm_grid = torch.nn.functional.normalize(grid, dim=-1)
                tdiff = 1.0 - (norm_grid[1:] * norm_grid[:-1]).sum(dim=-1)
                window_spatial_maps.append(tdiff.mean(dim=0).numpy())
                window_temporal_deltas.append(float(tdiff.mean().item()))
            else:
                window_spatial_maps.append(np.zeros((grid_h, grid_w), dtype=np.float32))
                window_temporal_deltas.append(0.0)

    return {
        "embeddings": np.stack(window_embeddings, axis=0).astype(np.float32),
        "spatial_maps": np.stack(window_spatial_maps, axis=0).astype(np.float32),
        "temporal_deltas": np.array(window_temporal_deltas, dtype=np.float32),
        "window_times": np.array(window_times, dtype=np.float32),
        "effective_fps": np.array([eff_fps], dtype=np.float32),
        "src_fps": np.array([src_fps], dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data_ucf"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_ucf/features"))
    parser.add_argument("--model", type=str, default="facebook/vjepa2-vitg-fpc64-384")
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--window-frames", type=int, default=16)
    parser.add_argument("--stride-frames", type=int, default=16)
    parser.add_argument("--max-seconds", type=float, default=32.0)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    cache_dir = Path(__file__).resolve().parent.parent / ".hf_cache"
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32

    print(f"Loading {args.model} on device={device} dtype={dtype} batch_size={args.batch_size}...", flush=True)
    t0 = time.time()
    processor = AutoVideoProcessor.from_pretrained(args.model, cache_dir=str(cache_dir), local_files_only=True)
    model = AutoModel.from_pretrained(
        args.model,
        dtype=dtype,
        attn_implementation="sdpa",
        cache_dir=str(cache_dir),
        local_files_only=True,
    ).to(device)
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s", flush=True)

    jobs = []
    for split in ["train", "test"]:
        for label_name, label_id in [("normal", 0), ("anomaly", 1)]:
            folder = args.data_dir / split / label_name
            if not folder.exists():
                continue
            for vp in sorted(folder.glob("*.mp4")):
                jobs.append((split, label_name, label_id, vp))

    t_all = time.time()
    for idx, (split, label_name, label_id, vp) in enumerate(jobs, start=1):
        out_path = args.out_dir / split / label_name / f"{vp.stem}.npz"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            print(f"[{idx}/{len(jobs)}] Cached {split}/{label_name}/{vp.name}", flush=True)
            continue

        t1 = time.time()
        feats = extract_video_batched(
            model=model,
            processor=processor,
            video_path=vp,
            device=device,
            dtype=dtype,
            target_fps=args.fps,
            window_frames=args.window_frames,
            stride_frames=args.stride_frames,
            max_seconds=args.max_seconds,
            batch_size=args.batch_size,
        )
        np.savez_compressed(
            out_path,
            **feats,
            label=np.array([label_id], dtype=np.int64),
            video_path=np.array([str(vp)]),
        )
        print(
            f"[{idx}/{len(jobs)}] {split}/{label_name}/{vp.name}: "
            f"{feats['embeddings'].shape[0]} windows in {time.time() - t1:.1f}s",
            flush=True,
        )

    print(f"Finished {len(jobs)} videos in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

import io
import json
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_url


REPO_ID = "jinmang2/ucf_crime"


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as resp:
            self.length = int(resp.headers["Content-Length"])
            self.final_url = resp.geturl()
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        self.pos = max(0, min(self.pos, self.length))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.length:
            return b""
        if size is None or size < 0:
            end = self.length - 1
        else:
            end = min(self.length - 1, self.pos + size - 1)
        req = urllib.request.Request(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def load_test_annotations() -> dict[str, list[tuple[int, int]]]:
    url = hf_hub_url(
        repo_id=REPO_ID,
        filename="UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt",
        repo_type="dataset",
    )
    text = urllib.request.urlopen(url).read().decode("utf-8")
    ann = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 6:
            continue
        name, cls = parts[0], parts[1]
        if cls != "RoadAccidents":
            continue
        s1, e1, s2, e2 = map(int, parts[2:6])
        intervals = []
        if s1 >= 0 and e1 > s1:
            intervals.append((s1, e1))
        if s2 >= 0 and e2 > s2:
            intervals.append((s2, e2))
        if intervals:
            ann[name] = intervals
    return ann


def extract_from_zip(
    zip_filename: str,
    filter_fn,
    out_dir: Path,
    max_videos: int,
    min_mb: float = 0.4,
    max_mb: float = 12.0,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url(repo_id=REPO_ID, filename=zip_filename, repo_type="dataset")
    items = []
    print(f"Opening {zip_filename} via HTTP Range...", flush=True)
    with HttpRangeFile(url) as hf_file:
        with zipfile.ZipFile(hf_file) as zf:
            candidates = [n for n in zf.namelist() if n.endswith(".mp4") and filter_fn(n)]
            sized = []
            for n in candidates:
                mb = zf.getinfo(n).file_size / (1024 * 1024)
                if min_mb <= mb <= max_mb:
                    sized.append((mb, n))
            sized.sort(key=lambda x: x[0])
            print(f"  Matching mp4s in size range [{min_mb}, {max_mb}] MB: {len(sized)}", flush=True)

            for mb, member in sized[:max_videos]:
                fname = Path(member).name
                dst = out_dir / fname
                if not dst.exists():
                    print(f"  Extracting {fname} ({mb:.1f} MB)...", flush=True)
                    dst.write_bytes(zf.read(member))
                else:
                    print(f"  Cached {fname} ({mb:.1f} MB)", flush=True)
                items.append({"filename": fname, "path": str(dst), "size_mb": round(mb, 2), "zip": zip_filename})
    return items


def main() -> None:
    base = Path("data_ucf")
    test_ann = load_test_annotations()
    test_anom_names = set(test_ann.keys())
    print(f"Official RoadAccidents test set size: {len(test_anom_names)}", flush=True)

    test_anom = extract_from_zip(
        "Anomaly-Videos-Part-3.zip",
        lambda n: "RoadAccidents/" in n and Path(n).name in test_anom_names,
        base / "test/anomaly",
        max_videos=15,
        min_mb=0.4,
        max_mb=15.0,
    )
    train_anom = extract_from_zip(
        "Anomaly-Videos-Part-3.zip",
        lambda n: "RoadAccidents/" in n and Path(n).name not in test_anom_names,
        base / "train/anomaly",
        max_videos=30,
        min_mb=0.5,
        max_mb=10.0,
    )
    test_norm = extract_from_zip(
        "Testing_Normal_Videos.zip",
        lambda n: "Normal_Videos" in n,
        base / "test/normal",
        max_videos=15,
        min_mb=0.5,
        max_mb=10.0,
    )
    train_norm = extract_from_zip(
        "Training-Normal-Videos-Part-1.zip",
        lambda n: "Normal_Videos" in n,
        base / "train/normal",
        max_videos=30,
        min_mb=0.5,
        max_mb=8.0,
    )

    manifest = {
        "train_anomaly": train_anom,
        "train_normal": train_norm,
        "test_anomaly": [
            {**item, "anomaly_frame_intervals": test_ann[item["filename"]]}
            for item in test_anom
        ],
        "test_normal": test_norm,
    }
    (base / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"\nDataset ready -> train: {len(train_anom)} anom + {len(train_norm)} norm | "
        f"test: {len(test_anom)} anom + {len(test_norm)} norm",
        flush=True,
    )


if __name__ == "__main__":
    main()

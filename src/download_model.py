import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main() -> None:
    cache_dir = Path(__file__).resolve().parent.parent / ".hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)

    repo_id = "facebook/vjepa2-vitg-fpc64-384"
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    for sib in info.siblings:
        size_mb = (sib.size or 0) / (1024 * 1024)
        print(f"  {sib.rfilename}: {size_mb:.1f} MB")

    path = snapshot_download(
        repo_id=repo_id,
        cache_dir=str(cache_dir),
        allow_patterns=["*.json", "*.safetensors"],
    )
    print(f"Downloaded to: {path}")


if __name__ == "__main__":
    main()

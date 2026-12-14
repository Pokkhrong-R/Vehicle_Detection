"""Pull multi-source aerial & military datasets directly onto Colab fast SSD (/content/raw_data)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import urlretrieve

import yaml


def _get_secret(env_name: str) -> Optional[str]:
    """Read an API token from environment variables or Google Colab Secrets."""
    val = os.environ.get(env_name)
    if val:
        return val.strip()
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get(env_name)
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    return None


def _pull_vedai(src: Dict[str, Any], target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    if list(target_dir.rglob("*_co.png")):
        print(f"[SKIP] {src['name']}: already present in {target_dir}")
        return target_dir

    urls = src["urls"]
    ann_tar = target_dir / "Annotations512.tar"
    print(f"[PULL] {src['name']}: downloading VEDAI annotations...")
    urlretrieve(urls["annotations"], ann_tar)
    with tarfile.open(ann_tar, "r") as tf:
        tf.extractall(target_dir)
    ann_tar.unlink(missing_ok=True)

    parts: List[Path] = []
    for idx, part_url in enumerate(urls["images_parts"], start=1):
        part_path = target_dir / f"Vehicules512.tar.{idx:03d}"
        print(f"[PULL] {src['name']}: downloading image part {idx}/{len(urls['images_parts'])}...")
        urlretrieve(part_url, part_path)
        parts.append(part_path)

    combined_tar = target_dir / "Vehicules512_combined.tar"
    with open(combined_tar, "wb") as out_f:
        for part_path in parts:
            with open(part_path, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f)
            part_path.unlink(missing_ok=True)

    with tarfile.open(combined_tar, "r") as tf:
        tf.extractall(target_dir)
    combined_tar.unlink(missing_ok=True)
    return target_dir


def _download_kaggle_zip(slug: str, target_dir: Path) -> None:
    """Download a public Kaggle dataset via the unauthenticated HTTP API (zip)."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = target_dir.parent / f".{target_dir.name}_kaggle.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    print(f"[PULL] {slug}: falling back to direct HTTP download ({url})...")
    try:
        urlretrieve(url, archive)
        shutil.unpack_archive(str(archive), str(target_dir))
    finally:
        archive.unlink(missing_ok=True)


def _pull_kaggle(slug: str, target_dir: Path, name: str) -> Path:
    print(f"[PULL] {name}: downloading Kaggle dataset '{slug}'...")
    cache_path: Optional[Path] = None
    try:
        import kagglehub  # type: ignore[import-not-found]

        cache_path = Path(kagglehub.dataset_download(slug))
    except Exception as exc:  # missing credentials / no network / kagglehub API change
        print(f"[WARN] kagglehub failed for '{slug}' ({exc}); retrying via direct HTTP API.")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if target_dir.is_symlink():
        target_dir.unlink()
    elif target_dir.exists():
        shutil.rmtree(target_dir)

    if cache_path is not None:
        try:
            os.symlink(cache_path.resolve(), target_dir)
        except OSError:
            shutil.copytree(cache_path, target_dir)
        return target_dir

    _download_kaggle_zip(slug, target_dir)
    return target_dir


def _pull_huggingface(src: Dict[str, Any], target_dir: Path) -> Path:
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    repo_id = src["repo_id"]
    token = _get_secret("HF_TOKEN")
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PULL] {src['name']}: downloading Hugging Face dataset '{repo_id}'...")
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target_dir),
            token=token,
        )
        # Extract any top-level zip/tar archives inside the snapshot
        for archive in list(target_dir.rglob("*.zip")):
            shutil.unpack_archive(str(archive), str(archive.parent))
            archive.unlink(missing_ok=True)
        return target_dir
    except Exception as exc:
        fallback_slug = src.get("fallback_kaggle_slug")
        if fallback_slug:
            print(f"[WARN] HF pull failed ({exc}); falling back to Kaggle '{fallback_slug}'")
            return _pull_kaggle(fallback_slug, target_dir, src["name"])
        raise


def _pull_roboflow(src: Dict[str, Any], target_dir: Path) -> Path:
    from roboflow import Roboflow  # type: ignore[import-not-found]

    api_key = _get_secret("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY not found in environment or Colab Secrets. "
            "Add ROBOFLOW_API_KEY in Colab Secrets before pulling Roboflow datasets."
        )

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(src["workspace"]).project(src["project"])

    req_version = src.get("version", "latest")
    if str(req_version).lower() == "latest":
        versions = project.versions()
        if not versions:
            raise RuntimeError(f"No exported versions found for {src['workspace']}/{src['project']}")
        version_num = max(int(v.version) for v in versions)
    else:
        version_num = int(req_version)

    fmt = str(src.get("export_format", "yolov8"))
    print(
        f"[PULL] {src['name']}: Roboflow {src['workspace']}/{src['project']} "
        f"v{version_num} (format={fmt})..."
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        project.version(version_num).download(fmt, location=str(target_dir), overwrite=True)
    except Exception as exc:
        if fmt != "yolov8":
            print(f"[WARN] Format '{fmt}' failed ({exc}); retrying with 'yolov8'")
            project.version(version_num).download("yolov8", location=str(target_dir), overwrite=True)
        else:
            raise
    return target_dir


def pull_all_datasets(
    config_path: Path,
    raw_root_override: Optional[Path] = None,
    only_sources: Optional[List[str]] = None,
) -> Dict[str, Path]:
    """Pull all enabled sources defined in configs/datasets.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_root = raw_root_override or Path(cfg["workspace"]["raw_root"])
    raw_root.mkdir(parents=True, exist_ok=True)
    pulled: Dict[str, Path] = {}

    for src in cfg.get("sources", []):
        name = str(src["name"])
        if not src.get("enabled", True):
            continue
        if only_sources and name not in only_sources:
            continue

        target_dir = raw_root / name
        provider = str(src["provider"]).lower()
        try:
            if provider == "vedai_url":
                pulled[name] = _pull_vedai(src, target_dir)
            elif provider == "huggingface":
                pulled[name] = _pull_huggingface(src, target_dir)
            elif provider == "kaggle":
                pulled[name] = _pull_kaggle(src["kaggle_slug"], target_dir, name)
            elif provider == "roboflow":
                pulled[name] = _pull_roboflow(src, target_dir)
            else:
                raise ValueError(f"Unsupported dataset provider: {provider}")
            print(f"[OK] {name} -> {pulled[name]}")
        except Exception as exc:
            print(f"[ERROR] Failed to pull '{name}': {exc}")

    return pulled


def upload_archive_to_hf(
    processed_root: Path,
    repo_id: str,
    archive_name: str = "processed_obb.tar",
    private: bool = True,
    token_env: str = "HF_TOKEN",
) -> str:
    """Pack processed_obb directory into a fast-extract .tar and upload to Private HF Dataset."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = _get_secret(token_env)
    if not token:
        raise RuntimeError(f"{token_env} not found in environment or Colab Secrets.")

    archive_path = processed_root.parent / archive_name
    print(f"[PACK] Creating {archive_path} from {processed_root} (uncompressed tar for fast I/O)...")
    with tarfile.open(archive_path, "w") as tf:
        tf.add(processed_root, arcname=processed_root.name)

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"[UPLOAD] Uploading {archive_name} ({size_mb:.1f} MB) to HF Dataset '{repo_id}' (private={private})...")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(archive_path),
        path_in_repo=archive_name,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"[DONE] Uploaded to https://huggingface.co/datasets/{repo_id}")
    return f"https://huggingface.co/datasets/{repo_id}"


def download_archive_from_hf(
    repo_id: str,
    dest_parent: Path,
    archive_name: str = "processed_obb.tar",
    token_env: str = "HF_TOKEN",
) -> Path:
    """Fast-pull processed_obb.tar from Private HF Dataset back onto Colab /content/."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    token = _get_secret(token_env)
    dest_parent.mkdir(parents=True, exist_ok=True)
    print(f"[PULL-HF] Downloading {archive_name} from {repo_id}...")
    tar_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=archive_name,
            repo_type="dataset",
            token=token,
            local_dir=str(dest_parent),
        )
    )
    print(f"[EXTRACT] Unpacking {tar_path} into {dest_parent}...")
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(dest_parent)
    tar_path.unlink(missing_ok=True)
    return dest_parent / "processed_obb"


def main() -> int:
    parser = argparse.ArgumentParser(description="Pull multi-source datasets into Colab SSD.")
    parser.add_argument("--config", default="configs/datasets.yaml", type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--only", nargs="*", default=None, help="Pull only specific source names.")
    args = parser.parse_args()

    pulled = pull_all_datasets(
        config_path=args.config,
        raw_root_override=args.raw_root,
        only_sources=args.only,
    )
    print(f"\n[SUMMARY] Successfully pulled {len(pulled)} source(s): {list(pulled.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

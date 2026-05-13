"""Download public ViT-Small checkpoints used to *initialize* LocSSL pretraining.

LocSSL pretraining starts from a generic ViT-S/16 encoder (the "ImageNet
warm-start" described in the manuscript's experimental setup). This script
fetches the publicly available weights to ``checkpoints/init/`` so the
pretraining pipeline is fully reproducible **offline** once the downloads
have been completed once.

Supported sources (all patch-16 compatible unless noted):

    dino_v1         Facebook AI, DINO v1 ViT-S/16 (patch 16, 83 MB).
                    Paper: arXiv:2104.14294.
                    URL:   facebook public CDN.

    dinov2          Meta AI, DINOv2 ViT-S/14 (patch 14, 85 MB).
                    Note: this is patch 14 while LocSSL's default backbone is
                    patch 16, so the weights cannot be directly loaded into
                    ``vit_small_patch16_224``. We still fetch it for reference
                    experiments / ablations.

    timm_imagenet   timm's supervised ViT-S/16 ImageNet-1K weights. This
                    requires network access to huggingface.co, which is not
                    always available in some regions. When available, timm
                    handles the cache automatically via ``timm.create_model``
                    with ``pretrained=True``; no explicit download is needed.

IMPORTANT — this is strictly an *initialization* for the LocSSL pretraining
stage. These files are **not** LocSSL-pretrained checkpoints. Our fine-tuning
and evaluation protocols never consume these files directly; the LocSSL
pretraining stage produces its own checkpoint.

Usage::

    python scripts/download_pretrained_init.py --source dino_v1
    python scripts/download_pretrained_init.py --source dinov2
    python scripts/download_pretrained_init.py --source dino_v1 dinov2 --verify

The ``--verify`` flag recomputes SHA256 of already-present files and refuses
to re-download if the hash matches the expected value below.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    key: str
    url: str
    filename: str
    expected_sha256: str | None
    patch_size: int
    description: str


SOURCES: dict[str, Source] = {
    "dino_v1": Source(
        key="dino_v1",
        url="https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth",
        filename="dino_vits16.pth",
        expected_sha256="1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7",
        patch_size=16,
        description="DINO v1 ViT-S/16 self-distillation weights (Caron et al. 2021).",
    ),
    "dinov2": Source(
        key="dinov2",
        url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        filename="dinov2_vits14.pth",
        expected_sha256="b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
        patch_size=14,
        description="DINOv2 ViT-S/14 (Oquab et al. 2024). Patch 14, not compatible with patch-16 backbones.",
    ),
}


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _download(url: str, dst: Path) -> None:
    """Stream a URL to disk with a tiny progress indicator."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "locssl-downloader"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", "0"))
        written = 0
        last_pct = -1
        tmp = dst.with_suffix(dst.suffix + ".part")
        with open(tmp, "wb") as f:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
                written += len(buf)
                if total:
                    pct = int(written * 100 / total)
                    if pct != last_pct and pct % 5 == 0:
                        print(
                            f"  .. {pct:3d}% ({written // 1024 // 1024} MiB / {total // 1024 // 1024} MiB)",
                            flush=True,
                        )
                        last_pct = pct
        tmp.replace(dst)


def _ensure_source(source: Source, output_dir: Path, verify: bool, force: bool) -> Path:
    dst = output_dir / source.filename
    if dst.exists():
        if force:
            print(f"[{source.key}] --force: removing existing {dst.name}")
            dst.unlink()
        else:
            if verify and source.expected_sha256:
                got = _sha256(dst)
                if got == source.expected_sha256:
                    print(f"[{source.key}] {dst.name} already present, SHA256 ok.")
                    return dst
                print(
                    f"[{source.key}] existing {dst.name} SHA256 mismatch (got {got[:12]}..), re-downloading."
                )
                dst.unlink()
            else:
                print(f"[{source.key}] {dst.name} already present (use --force to re-download).")
                return dst

    print(f"[{source.key}] downloading {source.url}")
    _download(source.url, dst)
    if source.expected_sha256:
        got = _sha256(dst)
        if got != source.expected_sha256:
            raise RuntimeError(
                f"SHA256 mismatch for {dst}: expected {source.expected_sha256}, got {got}"
            )
        print(f"[{source.key}] SHA256 verified: {got[:12]}..")
    print(f"[{source.key}] saved {dst.name} ({dst.stat().st_size // 1024 // 1024} MiB)")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public ViT-S init weights.")
    parser.add_argument(
        "--source",
        nargs="+",
        default=["dino_v1"],
        choices=sorted(SOURCES),
        help="One or more init sources to download.",
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints/init",
        help="Destination directory (default: checkpoints/init).",
    )
    parser.add_argument("--verify", action="store_true", help="Recompute SHA256 of existing files.")
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if file already exists."
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for key in args.source:
        try:
            _ensure_source(
                SOURCES[key], output_dir=output_dir, verify=args.verify, force=args.force
            )
        except Exception as e:
            print(f"[{key}] ERROR: {e}", file=sys.stderr)
            raise

    # Write a small manifest so downstream tooling can locate the files.
    manifest = output_dir / "MANIFEST.txt"
    with open(manifest, "w") as f:
        f.write("# LocSSL encoder-initialization checkpoints (ImageNet / DINO / DINOv2).\n")
        f.write("# These are NOT LocSSL-pretrained weights; they are only used to warm-start\n")
        f.write("# the ViT-S encoder before running `locssl-pretrain`.\n\n")
        for key in sorted(SOURCES):
            s = SOURCES[key]
            path = output_dir / s.filename
            present = "present" if path.exists() else "missing"
            size_mib = (path.stat().st_size // 1024 // 1024) if path.exists() else 0
            f.write(
                f"{key:14s} filename={s.filename} patch={s.patch_size} "
                f"sha256={s.expected_sha256 or 'n/a'} size={size_mib}MiB status={present}\n"
                f"{'':14s}  url={s.url}\n"
                f"{'':14s}  note={s.description}\n"
            )
    print(f"\nWrote {manifest}")


if __name__ == "__main__":
    main()

"""Assemble the folder of the hosted demo (a Hugging Face Space), without the large feature arrays.

    python -m scripts.build_space                      # writes build/hf-space/ (git-ignored)
    python -m scripts.build_space --upload <user>/zerodrift   # then uploads it (run `hf auth login` first)

The live demo normally reads about 4 GB of feature arrays. It only needs them to embed files, and every file it
shows is already embedded in the cache of eval/embeddings.py, so the Space ships that cache (about 170 MB), the
labels and metadata, the checkpoints and the saved LightGBM scores instead. load_split() then returns X = None
and the server runs as usual. See deploy/hf-space/HOWTO.md.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from utils.config import REPO_ROOT, load_config

DEPLOY = REPO_ROOT / "deploy" / "hf-space"
CODE = ("app", "data", "eval", "models", "utils", "configs", "results")  # tracked files of these folders
SKIP = ("app/screenshot.png", "app/web/screenshot.jpg", "app/web/screenshot-explorer.jpg")


def tracked(folders: tuple[str, ...]) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--", *folders], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    return [p for p in out.stdout.splitlines() if p not in SKIP and "__pycache__" not in p]


def data_files(cfg: dict) -> list[str]:
    """Files the server reads that are not in git: metadata, checkpoints, saved scores, the embedding cache, samples."""
    ft = cfg["data"]["file_type"]
    processed, results, ckpt = (Path(cfg["paths"][k]) for k in ("processed", "results", "checkpoints"))
    files = [processed / ft / f"meta_{s}.parquet" for s in ("train", "test", "challenge")]
    files += [processed / ft / "tags_challenge.parquet"]  # antivirus counts, when eval.error_analysis made them
    files += [ckpt / ft / "zerodrift.pt", results / "scores" / ft / "lgbm.parquet", results / "embeddings" / ft / "zerodrift.npz"]
    files += sorted(p.relative_to(REPO_ROOT) for p in (REPO_ROOT / ckpt / "wifi").glob("*") if p.is_file())
    files += sorted(p.relative_to(REPO_ROOT) for p in (REPO_ROOT / "data" / "raw" / "sample_logs").rglob("*") if p.is_file())
    return [str(f).replace("\\", "/") for f in files if (REPO_ROOT / f).exists()]


def build(out: Path) -> int:
    cfg = load_config()
    if out.exists():
        shutil.rmtree(out)
    files = tracked(CODE) + data_files(cfg)
    for rel in files:
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dest)
    for name in ("Dockerfile", "README.md", "requirements.txt"):
        shutil.copy2(DEPLOY / name, out / name)
    missing = [f for f in ("checkpoints/Dot_Net/zerodrift.pt", "results/embeddings/Dot_Net/zerodrift.npz") if not (out / f).exists()]
    if missing:
        raise SystemExit(f"Missing {missing}: train the model and run python -m eval.embeddings first")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {len(files) + 3} files, {size / 1e6:.0f} MB")
    return size


def upload(out: Path, repo: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo, repo_type="space", commit_message="Update the ZeroDrift demo",
                      delete_patterns=["*"])  # the Space holds exactly this folder
    print(f"Uploaded. The Space builds itself: https://huggingface.co/spaces/{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="build/hf-space", help="folder to write (git-ignored)")
    parser.add_argument("--upload", metavar="USER/SPACE", help="also upload the folder to this Space")
    args = parser.parse_args()
    out = REPO_ROOT / args.out
    build(out)
    if args.upload:
        upload(out, args.upload)


if __name__ == "__main__":
    main()

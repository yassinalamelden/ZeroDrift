"""WP1: download + vectorize the EMBER2024 subset named in the config.

Safety: this pulls feature JSONL only. Never download the separate EMBER2024-capa dataset.

    python -m scripts.download_data              # uses configs/config.yaml
"""
import thrember

from utils.config import load_config


def main() -> None:
    cfg = load_config()
    root = cfg["paths"]["data_root"]
    ftype = cfg["data"]["file_type"]
    for split in ("train", "test"):
        thrember.download_dataset(root, file_type=ftype, split=split)
    if cfg["data"]["include_challenge"]:
        thrember.download_dataset(root, split="challenge")
    thrember.create_vectorized_features(root)  # binary labels
    thrember.create_vectorized_features(
        root, label_type=cfg["data"]["label_type"], class_min=cfg["data"]["family_class_min"]
    )


if __name__ == "__main__":
    main()

"""Download the IMDB Large Movie Review dataset (50,000 reviews) and save it as one CSV.

Source: Maas et al. (2011), Stanford AI Lab - https://ai.stanford.edu/~amaas/data/sentiment/
The original 25k train + 25k test reviews are merged into a single file so that
we can make our own 80/20 split, as described in the project report.

If you already have Kaggle's "IMDB Dataset.csv", just copy it to data/IMDB_Dataset.csv
and skip this script.
"""
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, RAW_CSV

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
ARCHIVE = DATA_DIR / "aclImdb_v1.tar.gz"


def _progress(blocks, block_size, total):
    if blocks % 200:  # update roughly every 1.6 MB
        return
    done = min(blocks * block_size, total)
    print(f"\r  downloading... {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    if RAW_CSV.exists():
        print(f"Dataset already present: {RAW_CSV}")
        return

    if not ARCHIVE.exists():
        print(f"Fetching {URL}")
        urllib.request.urlretrieve(URL, ARCHIVE, _progress)
        print()

    print("Reading reviews from archive...")
    rows = []
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for member in tar:
            parts = Path(member.name).parts  # aclImdb/<split>/<label>/<id>.txt
            if len(parts) == 4 and parts[2] in ("pos", "neg") and member.name.endswith(".txt"):
                text = tar.extractfile(member).read().decode("utf-8")
                rows.append({"review": text,
                             "sentiment": "positive" if parts[2] == "pos" else "negative"})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(RAW_CSV, index=False)
    ARCHIVE.unlink()
    print(f"Saved {len(df):,} reviews to {RAW_CSV}")
    print(df["sentiment"].value_counts().to_string())


if __name__ == "__main__":
    main()

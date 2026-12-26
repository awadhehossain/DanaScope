import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (AEDES, CLIP_SAMPLES, METADATA_DIR, METADATA_WINGBEATS,
                        N_PER_SPECIES, RAW_WINGBEATS, ROOT, SEED, SPECIES_KEYWORDS, SR)


def find_species(parts):
    # Return (species label, index of the species folder) from a path's parts.
    for i, part in enumerate(parts):
        name = part.lower()
        for keyword, label in SPECIES_KEYWORDS.items():
            if keyword in name:
                return label, i
    return None, None


def scan_wingbeats(root):
    # List every .wav file under root with its species and recording group.
    rows, skipped = [], 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if not fn.lower().endswith(".wav"):
                continue
            path = Path(dirpath) / fn
            parts = path.relative_to(root).parts
            species, idx = find_species(parts[:-1])
            if species is None:
                skipped += 1
                continue
            # the folder right under the species folder = recording session
            group = parts[idx + 1] if idx + 1 < len(parts) - 1 else "all"
            rows.append({
                "path": path.relative_to(ROOT).as_posix(),
                "species": species,
                "group": f"{species}/{group}",
            })
    if skipped:
        print(f"Skipped {skipped} .wav files whose folder name matched no species.")
    return pd.DataFrame(rows)


def is_good_clip(path):
    # True if the clip is 8 kHz, mono and exactly 5,000 samples long.
    try:
        info = sf.info(str(ROOT / path))
    except RuntimeError:
        return False
    return info.samplerate == SR and info.channels == 1 and info.frames == CLIP_SAMPLES


def main(n_per_species):
    if not RAW_WINGBEATS.exists():
        sys.exit(f"Folder not found: {RAW_WINGBEATS}\nUnzip the Kaggle dataset there first.")

    print(f"Scanning {RAW_WINGBEATS} ...")
    meta = scan_wingbeats(RAW_WINGBEATS)
    if meta.empty:
        sys.exit("No .wav files found. Check that the dataset is unzipped in the right folder.")

    print("\nFiles found per species:")
    print(meta["species"].value_counts().to_string())
    print(f"Total: {len(meta):,} files")

    # take a few extra per species, so broken files can be dropped
    picked = []
    for species, files in meta.groupby("species"):
        n = min(len(files), n_per_species + 200)
        picked.append(files.sample(n=n, random_state=SEED))
    sample = pd.concat(picked, ignore_index=True)

    print("\nChecking the picked clips (8 kHz, mono, 5,000 samples) ...")
    good = sample["path"].map(is_good_clip)
    if (~good).any():
        print(f"Dropped {(~good).sum()} clips that failed the check.")
    sample = sample[good]

    sample = (sample.groupby("species", group_keys=False)
                    .head(n_per_species)
                    .reset_index(drop=True))
    sample["genus"] = sample["species"].str[:2].map({"Ae": "Aedes", "An": "Anopheles", "Cu": "Culex"})
    sample["is_aedes"] = sample["species"].isin(AEDES).astype(int)
    sample["source"] = "wingbeats"
    sample = sample[["path", "species", "genus", "is_aedes", "group", "source"]]

    counts = sample["species"].value_counts()
    print("\nClips kept per species:")
    print(counts.to_string())
    short = counts[counts < n_per_species]
    if len(short):
        print(f"\nWarning: these species have fewer than {n_per_species} good clips: {list(short.index)}")
    print("\nRecording groups per species:")
    print(sample.groupby("species")["group"].nunique().to_string())

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(METADATA_WINGBEATS, index=False)
    print(f"\nSaved {len(sample):,} rows to {METADATA_WINGBEATS.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Wingbeats metadata table.")
    parser.add_argument("--n-per-species", type=int, default=N_PER_SPECIES,
                        help="clips to keep per species (default 5000)")
    main(parser.parse_args().n_per_species)
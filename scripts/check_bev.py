
from pathlib import Path
import numpy as np

ROOT = Path(r"E:\BEV_SFCNet")

for split in ["mini_train", "mini_val"]:

    folder = ROOT / "features" / split
    files = sorted(folder.glob("*.npz"))

    print("\n" + "=" * 50)
    print("Dataset:", split)
    print("Number of files:", len(files))

    if len(files) == 0:
        print("ERROR: No BEV files found!")
        continue

    all_density = []
    all_occupancy = []

    for file in files[:20]:

        data = np.load(file)
        feat = data["feat"]

        assert feat.shape == (4, 200, 200), (
            f"Unexpected shape: {file.name}, {feat.shape}"
        )

        assert np.isfinite(feat).all(), (
            f"NaN or Inf found: {file.name}"
        )

        density = feat[0]
        occupancy = density > 0

        all_density.append(density.mean())
        all_occupancy.append(occupancy.mean())

    sample = np.load(files[0])["feat"]

    print("Feature shape:", sample.shape)
    print("Feature min:", sample.min())
    print("Feature max:", sample.max())
    print("Feature mean:", sample.mean())
    print("Density mean:", np.mean(all_density))
    print("Occupied grid ratio:", np.mean(all_occupancy))
    print("All checks passed for inspected files.")

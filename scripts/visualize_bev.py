
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"E:\BEV_SFCNet")

folder = ROOT / "features" / "mini_train"
files = sorted(folder.glob("*.npz"))

if len(files) == 0:
    raise RuntimeError("No BEV files found!")

data = np.load(files[0])
bev = data["feat"]

titles = [
    "Point Density",
    "Maximum Height",
    "Mean Height",
    "Mean Intensity"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for i, ax in enumerate(axes.flat):

    im = ax.imshow(
        bev[i],
        origin="lower",
        cmap="viridis"
    )

    ax.set_title(titles[i])
    ax.set_xlabel("BEV X Grid")
    ax.set_ylabel("BEV Y Grid")

    plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()

save_path = ROOT / "results" / "bev_visualization.png"

save_path.parent.mkdir(exist_ok=True)

plt.savefig(save_path, dpi=200)

plt.show()

print("Saved:", save_path)

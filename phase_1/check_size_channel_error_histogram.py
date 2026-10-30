import pathlib as plb
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

EXTS = {".jpg", ".jpeg", ".png"}


def read_one(path):
    try:
        with Image.open(path) as img:
            img.verify()              
        with Image.open(path) as img:
            img.load()               
            w, h = img.size
            return {"width": w, "height": h, "mode": img.mode, "ok": True}
    except Exception:
        return {"width": None, "height": None, "mode": None, "ok": False}


def collect_image_info(root):
    root = plb.Path(root)
    pictures = [p for p in root.rglob("*") if p.suffix.lower() in EXTS]
    rows = []
    for p in tqdm(pictures):
        info = read_one(p)
        rel = p.relative_to(root).parts
        info.update({
            "path": str(p),
            "source": rel[0],                       # Augmented / Original Image
            "class": p.parent.name,                 # FreshApple...
            "label": "Fresh" if p.parent.name.startswith("Fresh") else "Rotten",
        })
        rows.append(info)
    df = pd.DataFrame(rows)
    df.to_csv("image_info.csv", index=False)
    df.loc[~df.ok, "path"].to_csv("bad_images.txt", index=False, header=False)
    return df


def plot_eda(df):
    good = df[df.ok].copy()
    good["ratio"] = good.width / good.height

    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    for src, g in good.groupby("source"):
        ax[0].hist(g.width, bins=50, alpha=0.6, label=src)
        ax[1].hist(g.height, bins=50, alpha=0.6, label=src)
        ax[2].hist(g.ratio, bins=50, alpha=0.6, label=src)
    ax[0].set_title("Width"); ax[1].set_title("Height"); ax[2].set_title("W/H ratio")
    ax[0].legend()
    good.groupby(["source", "mode"]).size().unstack(0).plot.bar(ax=ax[3], title="Channel mode")
    plt.tight_layout()
    plt.savefig("eda_size.png", dpi=150)
    plt.show()


df = collect_image_info("datasets")
print(len(df), "images,", (~df.ok).sum(), "Error images")
print(df.groupby("source")[["width", "height"]].describe())
print(df["mode"].value_counts())
print(df.groupby(["source", "class"]).size().unstack(0))  
plot_eda(df)
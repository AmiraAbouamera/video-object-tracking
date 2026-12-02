"""
Phase 1: MOT17 download, inspection and split.
Usage:  python prepare_mot17.py
Outputs: outputs/dataset_summary.csv, outputs/split.json
"""
import os
import json
import zipfile
import subprocess
import configparser
import pandas as pd

DATA_DIR = "data"
ROOT = f"{DATA_DIR}/MOT17/train"
OUT_DIR = "outputs"
URL = "https://motchallenge.net/data/MOT17.zip"
COLS = ["frame", "id", "x", "y", "w", "h", "flag", "cls", "vis"]
FOLDER_SUFFIX = "FRCNN"   # images and gt are identical in DPM/FRCNN/SDP

VALIDATION = ["MOT17-02", "MOT17-04", "MOT17-10", "MOT17-11"]
HELD_OUT = ["MOT17-05", "MOT17-09", "MOT17-13"]
N_HARD = 3   # hard sequences = top 3 by % of heavily occluded boxes


def download():
    # The download is complete only if all 21 sequence folders exist (7 videos x 3 copies)
    if os.path.isdir(ROOT) and len(os.listdir(ROOT)) >= 21:
        print("Data already exists, skipping download.")
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = f"{DATA_DIR}/MOT17.zip"
    subprocess.run(["wget", "-q", "--show-progress", "-O", zip_path, URL], check=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    print("Download and extraction done.")


def summarize():
    seqs = sorted({d.rsplit("-", 1)[0] for d in os.listdir(ROOT)})
    rows = []
    for s in seqs:
        folder = f"{ROOT}/{s}-{FOLDER_SUFFIX}"
        cfg = configparser.ConfigParser()
        cfg.read(f"{folder}/seqinfo.ini")
        info = cfg["Sequence"]
        gt = pd.read_csv(f"{folder}/gt/gt.txt", header=None, names=COLS)
        print(s, gt.cls.value_counts().to_dict())   # classes present in the ground truth
        ped = gt[(gt.cls == 1) & (gt.flag == 1)]     # evaluation: pedestrians only, flag == 1
        n_frames, fps = int(info["seqlength"]), int(info["framerate"])
        rows.append({
            "Sequence": s,
            "FPS": fps,
            "Frames": n_frames,
            "Duration (s)": round(n_frames / fps, 1),
            "Resolution": f'{info["imwidth"]}x{info["imheight"]}',
            "Unique people (IDs)": ped.id.nunique(),
            "Total boxes": len(ped),
            "Boxes/frame": round(len(ped) / n_frames, 1),
            "Mean visibility": round(ped.vis.mean(), 2),
            "% heavily occluded (vis<0.5)": round((ped.vis < 0.5).mean() * 100, 1),
        })
    return pd.DataFrame(rows)


def main():
    download()
    os.makedirs(OUT_DIR, exist_ok=True)

    df = summarize()
    df.to_csv(f"{OUT_DIR}/dataset_summary.csv", index=False)
    print()
    print(df.to_string(index=False))

    hard = (df.sort_values("% heavily occluded (vis<0.5)", ascending=False)
              ["Sequence"].head(N_HARD).tolist())
    split = {
        "dataset": "MOT17 train sequences (images/gt read from the FRCNN folder)",
        "folder_suffix": FOLDER_SUFFIX,
        "validation": VALIDATION,
        "held_out": HELD_OUT,
        "hard_sequences": hard,
        "hard_rule": f"top {N_HARD} sequences by % of pedestrian boxes with visibility < 0.5",
        "eval_class": 1,
        "mot_format": "frame, id, x, y, w, h, conf",
    }
    with open(f"{OUT_DIR}/split.json", "w") as f:
        json.dump(split, f, indent=2)
    print("\nSplit saved:", json.dumps(split, indent=2))


if __name__ == "__main__":
    main()

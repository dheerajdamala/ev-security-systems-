"""Phase 3: Build sender-disjoint, deduplicated real VeReMi-Extension working dataset."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROC_DIR = Path(r"E:\final\Week7\kaggle\kaggle_run_2\veremi_ext\processed_csv")
SPLIT_PATH = Path(r"E:\final\Week7\kaggle\sender_split_manifest.csv")
OUT_CSV_GZ = Path(r"E:\final\Week7\outputs\metrics\real_veremi_working.csv.gz")
OUT_META = Path(r"E:\final\Week7\outputs\metrics\real_veremi_split_summary.json")


def main():
    split_df = pd.read_csv(SPLIT_PATH)
    sender_to_part = dict(zip(split_df["sender"].astype(int), split_df["partition"]))

    # Sample up to 3,000 attack rows per class (1..19) from their respective attack archives
    # and up to 20,000 normal rows (class 0) from ConstPos_0709 & ConstPos_1416 (avoiding cross-archive 0-repeats)
    rng = np.random.default_rng(42)
    collected = []

    # 1. Normal class 0 from two reference time-of-day archives
    for norm_file in ["ConstPos_0709.csv.gz", "ConstPos_1416.csv.gz"]:
        df = pd.read_csv(PROC_DIR / norm_file, compression="gzip")
        df0 = df[df["attackType"] == 0].copy()
        df0["partition"] = df0["sender"].map(sender_to_part)
        df0 = df0.dropna(subset=["partition"])
        # Sample by sender to preserve contiguous trajectories
        sampled_parts = []
        for part, target_n in [("train", 6000), ("d_ref", 2000), ("test", 2000)]:
            sub = df0[df0["partition"] == part]
            senders = sub["sender"].unique()
            rng.shuffle(senders)
            acc = []
            tot = 0
            for s in senders:
                s_rows = sub[sub["sender"] == s]
                acc.append(s_rows)
                tot += len(s_rows)
                if tot >= target_n:
                    break
            if acc:
                sampled_parts.append(pd.concat(acc, ignore_index=True).iloc[:target_n])
        collected.extend(sampled_parts)
        print(f"Sampled normal class 0 from {norm_file}")

    # 2. Attack classes 1..19 from all 38 archives (each archive contributes its attackType > 0)
    class_collected = {c: {"train": [], "d_ref": [], "test": []} for c in range(1, 20)}
    class_counts = {c: {"train": 0, "d_ref": 0, "test": 0} for c in range(1, 20)}
    targets = {"train": 1200, "d_ref": 400, "test": 400}

    for fpath in sorted(PROC_DIR.glob("*.csv.gz")):
        for chunk in pd.read_csv(fpath, compression="gzip", chunksize=500_000):
            atk_df = chunk[chunk["attackType"] > 0]
            if atk_df.empty:
                continue
            atk_df = atk_df.copy()
            atk_df["partition"] = atk_df["sender"].map(sender_to_part)
            atk_df = atk_df.dropna(subset=["partition"])
            for (c, part), grp in atk_df.groupby(["attackType", "partition"]):
                c = int(c)
                if class_counts[c][part] >= targets[part]:
                    continue
                need = targets[part] - class_counts[c][part]
                take = grp.iloc[:need]
                class_collected[c][part].append(take)
                class_counts[c][part] += len(take)

    for c in range(1, 20):
        for part in ["train", "d_ref", "test"]:
            if class_collected[c][part]:
                collected.append(pd.concat(class_collected[c][part], ignore_index=True))

    out_df = pd.concat(collected, ignore_index=True)
    # Full BSM tuple deduplication
    out_df = out_df.drop_duplicates(
        subset=["sender", "sendTime", "pos_x", "pos_y", "spd_x", "spd_y", "attackType"]
    ).reset_index(drop=True)

    # Verify strict sender-disjointness
    tr_s = set(out_df[out_df["partition"] == "train"]["sender"])
    dr_s = set(out_df[out_df["partition"] == "d_ref"]["sender"])
    te_s = set(out_df[out_df["partition"] == "test"]["sender"])
    assert tr_s.isdisjoint(dr_s) and tr_s.isdisjoint(te_s) and dr_s.isdisjoint(te_s), "Sender leakage detected!"

    out_df.to_csv(OUT_CSV_GZ, index=False, compression="gzip")
    summary = {
        "total_rows": int(len(out_df)),
        "partition_counts": out_df["partition"].value_counts().to_dict(),
        "unique_senders": {"train": len(tr_s), "d_ref": len(dr_s), "test": len(te_s)},
        "class_counts": out_df["attackType"].value_counts().sort_index().to_dict(),
        "provenance": "REAL_VEREMI_OBS",
    }
    OUT_META.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("REAL VEREMI WORKING SPLIT:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


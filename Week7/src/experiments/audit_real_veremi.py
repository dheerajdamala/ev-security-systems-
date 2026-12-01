"""Phase 1 & 2: Streaming integrity & duplicate audit of all 38 real VeReMi-Extension CSV.GZ files."""

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd


PROC_DIR = Path(r"E:\final\Week7\kaggle\kaggle_run_2\veremi_ext\processed_csv")
MANIFEST_PATH = Path(r"E:\final\Week7\kaggle\conversion_manifest.csv")
OUT_DIR = Path(r"E:\final\Week7\outputs\metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_COLS = [
    "sender", "sendTime", "pos_x", "pos_y", "spd_x", "spd_y",
    "acl_x", "acl_y", "hed_x", "hed_y", "attackType", "source_archive", "provenance",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = pd.read_csv(MANIFEST_PATH)
    file_rows = []
    total_rows = 0
    total_nans = 0
    class_counts_before = {c: 0 for c in range(20)}

    # Track unique BSM hashes for exact cross-archive duplicate check (using 64-bit pandas hash)
    # Process chunked to keep RAM low
    seen_st_hashes = set()
    seen_full_hashes = set()
    dup_st_only = 0
    dup_full_bsm = 0
    dup_full_by_class = {c: 0 for c in range(20)}
    unique_by_class = {c: 0 for c in range(20)}

    for idx, mrow in manifest.iterrows():
        csv_name = mrow["csv_gz"]
        expected_rows = int(mrow["rows"])
        fpath = PROC_DIR / csv_name
        exists = fpath.exists()
        fsize = fpath.stat().st_size if exists else 0
        fsha = sha256_file(fpath) if exists else ""

        actual_rows = 0
        file_nans = 0
        cols_ok = False

        if exists:
            for chunk in pd.read_csv(fpath, compression="gzip", chunksize=500_000):
                if actual_rows == 0:
                    cols_ok = (list(chunk.columns) == EXPECTED_COLS)
                actual_rows += len(chunk)
                file_nans += int(chunk.isna().sum().sum())

                vc = chunk["attackType"].value_counts().to_dict()
                for k, v in vc.items():
                    class_counts_before[int(k)] = class_counts_before.get(int(k), 0) + int(v)

                # Fast 64-bit hashing for (sender, sendTime) vs full BSM tuple
                h_st = pd.util.hash_pandas_object(chunk[["sender", "sendTime"]], index=False).to_numpy()
                h_full = pd.util.hash_pandas_object(
                    chunk[["sender", "sendTime", "pos_x", "pos_y", "spd_x", "spd_y", "attackType"]],
                    index=False,
                ).to_numpy()
                atks = chunk["attackType"].to_numpy()

                for hs, hf, atk in zip(h_st, h_full, atks):
                    hs_i, hf_i, a_i = int(hs), int(hf), int(atk)
                    if hs_i in seen_st_hashes:
                        dup_st_only += 1
                    else:
                        seen_st_hashes.add(hs_i)

                    if hf_i in seen_full_hashes:
                        dup_full_bsm += 1
                        dup_full_by_class[a_i] = dup_full_by_class.get(a_i, 0) + 1
                    else:
                        seen_full_hashes.add(hf_i)
                        unique_by_class[a_i] = unique_by_class.get(a_i, 0) + 1

        total_rows += actual_rows
        total_nans += file_nans
        file_rows.append({
            "csv_gz": csv_name,
            "exists": exists,
            "size_bytes": fsize,
            "sha256": fsha,
            "manifest_rows": expected_rows,
            "actual_rows": actual_rows,
            "row_match": (actual_rows == expected_rows),
            "cols_ok": cols_ok,
            "nans": file_nans,
        })
        print(f"[{idx+1}/38] {csv_name}: rows={actual_rows} (match={actual_rows == expected_rows}), nans={file_nans}")

    pd.DataFrame(file_rows).to_csv(OUT_DIR / "local_veremi_file_audit.csv", index=False)
    summary = {
        "files_verified": len(file_rows),
        "all_exist": all(r["exists"] for r in file_rows),
        "all_row_match": all(r["row_match"] for r in file_rows),
        "all_cols_ok": all(r["cols_ok"] for r in file_rows),
        "total_rows_before_dedup": total_rows,
        "total_nans": total_nans,
        "dup_sender_sendTime_only": dup_st_only,
        "dup_full_bsm_tuple": dup_full_bsm,
        "unique_rows_after_full_dedup": total_rows - dup_full_bsm,
        "class_counts_before_dedup": class_counts_before,
        "dup_full_by_class": dup_full_by_class,
        "class_counts_after_full_dedup": unique_by_class,
    }
    (OUT_DIR / "local_veremi_integrity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()


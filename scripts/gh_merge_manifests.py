#!/usr/bin/env python3
"""Merge manifest/pieces/*.parquet into manifest/{waves,sources}.parquet on the HF repo."""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = os.environ.get("HF_REPO", "hello-test1/SVSUltra-48k")
TOKEN = os.environ["HF_TOKEN"]
API = HfApi(token=TOKEN)

WAVE_COLS = ["wave_id", "pool", "path", "n_tracks", "hours", "bytes", "sha256", "status", "created_at", "uploaded_at"]
SRC_COLS = ["track_id", "wave_id", "pool", "item", "filename", "url", "status", "sr", "codec", "bits",
            "duration", "bit_rate", "sha256", "native48", "reasons", "title", "artist", "album", "track_title",
            "date", "gate_hi_abs_dbfs", "gate_hi_rel_ref_db", "gate_hi_gap_db", "gate_hf_excess_db",
            "gate_kink_db_per_khz", "gate_cutoff_khz", "gate_ref_db"]


def main():
    work = Path(tempfile.mkdtemp(prefix="svsu-merge-"))
    files = API.list_repo_files(REPO, repo_type="dataset")
    pieces = [f for f in files if f.startswith("manifest/pieces/") and f.endswith(".parquet")]
    print("pieces:", len(pieces))

    # local (old) manifests
    waves_parts, src_parts = [], []
    if "manifest/waves.parquet" in files:
        waves_parts.append(pd.read_parquet(hf_hub_download(REPO, "manifest/waves.parquet", repo_type="dataset", local_dir=str(work))))
    if "manifest/sources.parquet" in files:
        src_parts.append(pd.read_parquet(hf_hub_download(REPO, "manifest/sources.parquet", repo_type="dataset", local_dir=str(work))))

    for f in pieces:
        lp = hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(work / "pieces"))
        df = pd.read_parquet(lp)
        if f.endswith("-waves.parquet"):
            waves_parts.append(df)
        elif f.endswith("-sources.parquet"):
            src_parts.append(df)

    waves = pd.concat(waves_parts, ignore_index=True) if waves_parts else pd.DataFrame(columns=WAVE_COLS)
    sources = pd.concat(src_parts, ignore_index=True) if src_parts else pd.DataFrame(columns=SRC_COLS)

    waves["wave_id"] = waves["wave_id"].astype(str)
    sources["wave_id"] = sources["wave_id"].astype(str)
    sources["track_id"] = sources["track_id"].astype(str)

    waves = waves.drop_duplicates(subset=["wave_id"], keep="last").sort_values("wave_id").reset_index(drop=True)
    sources = sources.drop_duplicates(subset=["track_id"], keep="last").sort_values("track_id").reset_index(drop=True)

    # wave tar present on the repo but manifest says otherwise -> mark uploaded
    present_tars = set(f for f in files if f.startswith("raw/") and f.endswith(".tar"))
    mask = (waves["status"] != "uploaded") & (waves["path"].isin(present_tars))
    if mask.any():
        waves.loc[mask, "status"] = "uploaded"
        print("fixed status for", int(mask.sum()), "waves present on repo")

    n_uploaded = int((waves["status"] == "uploaded").sum())
    tot_h = float(pd.to_numeric(waves["hours"], errors="coerce").sum())
    tot_gb = float(pd.to_numeric(waves["bytes"], errors="coerce").sum()) / 1e9
    print(f"waves={len(waves)} (uploaded {n_uploaded}) hours={tot_h:.2f} bytes={tot_gb:.2f} GB sources={len(sources)}")
    print("by pool:", waves.groupby("pool")["hours"].sum().round(2).to_dict())

    wp, sp = work / "waves.parquet", work / "sources.parquet"
    waves.to_parquet(wp, index=False)
    sources.to_parquet(sp, index=False)
    import time

    def upload_retry(path, path_in_repo, msg):
        last = None
        for attempt in range(6):
            try:
                API.upload_file(path_or_fileobj=str(path), path_in_repo=path_in_repo, repo_id=REPO,
                                repo_type="dataset", commit_message=msg)
                return
            except Exception as e:
                last = e
                print(f"upload {path_in_repo} attempt {attempt} failed: {type(e).__name__} {str(e)[:160]}")
                time.sleep(min(120, 20 * (attempt + 1)))
        raise last

    upload_retry(wp, "manifest/waves.parquet", f"manifest: merge waves ({len(waves)} waves, {tot_h:.2f} h)")
    upload_retry(sp, "manifest/sources.parquet", f"manifest: merge sources ({len(sources)} tracks)")
    print("manifest updated")


if __name__ == "__main__":
    main()

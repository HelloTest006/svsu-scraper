#!/usr/bin/env python3
"""GitHub Actions scraping worker for SVSUltra (stateless; state lives on the HF hub).

State on HF dataset repo:
  state/item_pool.parquet                 candidate items (rank, identifier, pool, query)
  state/claims/*.jsonl                    item-level claims (one json per line: {"item": ...})
  manifest/pieces/<run>-s<shard>-waves.parquet / -sources.parquet
  raw/<pool>/wave-<wave_id>.tar           (wave_id = gh-<run>-s<shard>-<k>)

Commit-rate control: HF allows 128 commits/hour per repo, so uploads are batched
into a single `create_commit` (N wave tars + pieces parquet + claims jsonl) whenever
BATCH_WAVES waves are pending or BATCH_MINUTES elapsed since the last commit.

Flow: load pool + claims (jsonl + pieces-derived) -> unclaimed items for this shard ->
per item (tracks processed in parallel threads):
  archive.org metadata -> flac list -> url ffprobe (skip non-48k) -> curl download ->
  ffprobe -> native-48k gate -> wavepool -> wave tar -> batched commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svsu.gate import analyze_file, DEFAULT_THRESHOLDS  # noqa: E402
from svsu.probe import ffprobe_info  # noqa: E402

REPO = os.environ.get("HF_REPO", "hello-test1/SVSUltra-48k")
TOKEN = os.environ["HF_TOKEN"]
API = HfApi(token=TOKEN)
S = requests.Session()
S.headers["User-Agent"] = "SVSUltra-GH/0.1 (dataset scraper)"

MIN_TRACK_BYTES = 2_000_000
MAX_TRACK_BYTES = 120_000_000
MIN_TRACK_SECONDS = 20
MAX_TRACK_SECONDS = 1800
WAVE_TARGET_BYTES = 1_300_000_000
WAVE_MAX_TRACKS = 25
WAVE_TARGET_HOURS = 1.3
BATCH_WAVES = 3
BATCH_MINUTES = 12.0

SRC_COLS = ["track_id", "wave_id", "pool", "item", "filename", "url", "status", "sr", "codec", "bits",
            "duration", "bit_rate", "sha256", "native48", "reasons", "title", "artist", "album", "track_title",
            "date", "gate_hi_abs_dbfs", "gate_hi_rel_ref_db", "gate_hi_gap_db", "gate_hf_excess_db",
            "gate_kink_db_per_khz", "gate_cutoff_khz", "gate_ref_db"]
WAVE_COLS = ["wave_id", "pool", "path", "n_tracks", "hours", "bytes", "sha256", "status", "created_at", "uploaded_at"]


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_url(url: str) -> dict:
    cmd = ["ffprobe", "-v", "error", "-rw_timeout", "15000000",
           "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_raw_sample,duration",
           "-of", "json", url]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=35)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip()[:200])
    j = json.loads(p.stdout or "{}")
    st = (j.get("streams") or [{}])[0]
    return {"codec": st.get("codec_name"), "sample_rate": int(st.get("sample_rate") or 0),
            "channels": int(st.get("channels") or 0), "bits": int(st.get("bits_per_raw_sample") or 0),
            "duration": float(st.get("duration") or 0)}


def download(url: str, size: int, dst: Path) -> str:
    last = ""
    for attempt in range(2):
        dst.unlink(missing_ok=True)
        cmd = ["curl", "-sS", "--fail", "-L", "--max-time", "420",
               "--speed-limit", "8000", "--speed-time", "30", "-o", str(dst), url]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=450)
            if p.returncode == 0 and dst.exists() and (not size or dst.stat().st_size == size):
                return sha256_file(dst)
            last = (p.stderr or "").strip()[:160] or f"curl exit {p.returncode}"
        except subprocess.TimeoutExpired:
            last = "curl timeout"
        time.sleep(2)
    raise IOError(f"download failed: {last}")


def ia_metadata(ident: str) -> dict:
    r = S.get(f"https://archive.org/metadata/{ident}", timeout=(15, 90))
    r.raise_for_status()
    return r.json()


def item_flacs(meta: dict):
    md = meta.get("metadata", {}) or {}
    item_title = md.get("title") or ""
    creator = md.get("creator") or ""
    date = md.get("date") or ""
    out = []
    for f in meta.get("files", []):
        if "flac" not in f.get("format", "").lower() or not f.get("name", "").lower().endswith(".flac"):
            continue
        sz = int(f.get("size") or 0)
        if not (MIN_TRACK_BYTES <= sz <= MAX_TRACK_BYTES):
            continue
        length = None
        try:
            if f.get("length"):
                length = float(f["length"])
        except Exception:
            length = None
        if length is not None and (length < MIN_TRACK_SECONDS or length > MAX_TRACK_SECONDS):
            continue
        out.append({"name": f["name"], "size": sz, "length": length,
                    "title": f.get("title") or item_title, "artist": f.get("artist") or creator,
                    "album": f.get("album") or item_title, "date": date, "track": f.get("track")})
    out.sort(key=lambda x: x["size"])
    return out


def process_file(ident: str, pool_name: str, f: dict, dl_dir: Path, pool_dir: Path, seq_lock, seq_box, run_id, shard):
    """URL-probe -> download -> probe -> gate one candidate file. Returns a dict describing the outcome."""
    t0 = time.time()
    url = f"https://archive.org/download/{ident}/{urllib.parse.quote(f['name'])}"
    out = {"ident": ident, "name": f["name"], "t": 0.0, "skip": None, "passed": False}
    try:
        ui = probe_url(url)
    except Exception as e:
        ui = None
        out["err"] = f"urlprobe:{type(e).__name__}:{str(e)[:120]}"
    if ui and ui["sample_rate"] and ui["sample_rate"] != 48000:
        out["skip"] = "sr_url"
        return out
    if ui and ui["duration"] and (ui["duration"] <= MIN_TRACK_SECONDS or ui["duration"] > MAX_TRACK_SECONDS):
        out["skip"] = "dur_url"
        return out
    with seq_lock:
        seq = seq_box[0]
        seq_box[0] += 1
    dst = dl_dir / f"{seq}.flac"
    try:
        sha = download(url, f["size"], dst)
    except Exception as e:
        out["skip"] = "dl_fail"
        out["err"] = str(e)[:120]
        return out
    out["t"] = round(time.time() - t0, 1)
    try:
        info = ffprobe_info(str(dst))
    except Exception as e:
        dst.unlink(missing_ok=True)
        out["skip"] = "probe_fail"
        out["err"] = f"ffprobe:{type(e).__name__}:{str(e)[:120]}"
        return out
    sr, dur = info["sample_rate"], info["duration"]
    if sr != 48000 or not (MIN_TRACK_SECONDS < dur <= MAX_TRACK_SECONDS):
        dst.unlink(missing_ok=True)
        out["skip"] = "sr" if sr != 48000 else "dur"
        return out
    try:
        g = analyze_file(str(dst), max_seconds=300)
    except Exception:
        dst.unlink(missing_ok=True)
        out["skip"] = "gate_err"
        return out
    if not g["native48"]:
        dst.unlink(missing_ok=True)
        out["skip"] = "gate:" + ",".join(g["reasons"])[:60]
        return out
    m = g["metrics"]
    tid = f"gh-{run_id}-s{shard}-{seq}"
    flacp = pool_dir / f"{tid}.flac"
    jsonp = pool_dir / f"{tid}.json"
    os.replace(dst, flacp)
    sidecar = {"track_id": tid, "pool": pool_name, "item": ident, "file": f["name"], "url": url,
               "title": f["title"], "artist": f["artist"], "album": f["album"], "track": f["track"],
               "date": f["date"], "sample_rate": sr, "bits": int(info["bits_per_raw_sample"] or 0),
               "codec": info["codec"], "bit_rate": info["bit_rate"], "duration": dur, "size": f["size"],
               "sha256": sha, "gate": m, "gate_thresholds": DEFAULT_THRESHOLDS, "gate_version": "p0-final",
               "source_run": run_id}
    jsonp.write_text(json.dumps(sidecar, ensure_ascii=False))
    srec = {"track_id": tid, "wave_id": "", "pool": pool_name, "item": ident, "filename": f["name"], "url": url,
            "status": "uploaded", "sr": sr, "codec": info["codec"], "bits": int(info["bits_per_raw_sample"] or 0),
            "duration": dur, "bit_rate": info["bit_rate"], "sha256": sha, "native48": 1, "reasons": "",
            "title": f["title"], "artist": f["artist"], "album": f["album"], "track_title": f["title"],
            "date": f["date"],
            "gate_hi_abs_dbfs": round(m.get("hi_abs_dbfs", 0), 3),
            "gate_hi_rel_ref_db": round(m.get("hi_rel_ref_db", 0), 3),
            "gate_hi_gap_db": round(m.get("hi_gap_db", 0), 3),
            "gate_hf_excess_db": round(m.get("hf_excess_db", 0), 3),
            "gate_kink_db_per_khz": round(m.get("kink_db_per_khz", 0), 3),
            "gate_cutoff_khz": round(m.get("cutoff_khz", 0), 3),
            "gate_ref_db": round(m.get("ref_db", 0), 3)}
    out["passed"] = True
    out["rec"] = {"tid": tid, "flac": str(flacp), "json": str(jsonp), "duration": dur,
                  "bytes": flacp.stat().st_size, "pool": pool_name, "srec": srec}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=330.0)
    ap.add_argument("--items", type=int, default=0, help="max items this run (0 unlimited)")
    ap.add_argument("--threads", type=int, default=4, help="parallel track workers inside a shard")
    ap.add_argument("--wave-bytes", type=float, default=WAVE_TARGET_BYTES)
    args = ap.parse_args()
    if args.shard >= args.shards:
        log(f"shard {args.shard} >= shards {args.shards}: nothing to do")
        return

    t0 = time.time()
    budget = args.max_minutes * 60
    run_id = os.environ.get("GH_RUN_ID") or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    work = Path(tempfile.mkdtemp(prefix="svsu-gh-"))
    dl_dir, pool_dir, tar_dir = work / "dl", work / "pool", work / "tars"
    for d in (dl_dir, pool_dir, tar_dir):
        d.mkdir(parents=True, exist_ok=True)
    claims_path_repo = f"state/claims/gh-{run_id}-s{args.shard}.jsonl"
    pieces_waves_repo = f"manifest/pieces/{run_id}-s{args.shard}-waves.parquet"
    pieces_sources_repo = f"manifest/pieces/{run_id}-s{args.shard}-sources.parquet"
    log(f"run_id={run_id} shard={args.shard}/{args.shards} max_minutes={args.max_minutes} items={args.items} threads={args.threads}")

    # ---- load state from HF (claims jsonl + items present in sources pieces)
    files = API.list_repo_files(REPO, repo_type="dataset")
    pool_path = hf_hub_download(REPO, "state/item_pool.parquet", repo_type="dataset", local_dir=str(work / "state"))
    pool = pd.read_parquet(pool_path)
    claimed = set()
    n_claim_files = 0
    for f in files:
        if f.startswith("state/claims/") and f.endswith(".jsonl"):
            lp = hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(work / "state"))
            n_claim_files += 1
            with open(lp, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        claimed.add(json.loads(line)["item"])
                    except Exception:
                        pass
    for f in files:
        if f.startswith("manifest/pieces/") and f.endswith("-sources.parquet"):
            try:
                lp = hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(work / "state" / "pieces"))
                claimed.update(pd.read_parquet(lp, columns=["item"])["item"].astype(str).unique())
            except Exception as e:
                log("piece claims read failed:", f, type(e).__name__)
    cand = pool[~pool["identifier"].isin(claimed)].sort_values("rank").reset_index(drop=True)
    cand = cand[cand.index % args.shards == args.shard]
    log(f"pool={len(pool)} claim_files={n_claim_files} claimed={len(claimed)} unclaimed={len(pool)-len(claimed)} this_shard={len(cand)}")

    st = {"seq": 0, "wave_k": 0, "pool_files": [], "pool_bytes": 0, "pool_hours": 0.0,
          "waves": [], "sources": [], "claims": [], "pending_tars": [], "last_commit": time.time()}
    seq_lock = threading.Lock()
    seq_box = [0]

    def write_local_files():
        wp, sp, cp = work / "pw.parquet", work / "ps.parquet", work / "claims.jsonl"
        if st["waves"] or st["sources"]:
            pd.DataFrame(st["waves"], columns=WAVE_COLS).to_parquet(wp, index=False)
            pd.DataFrame(st["sources"], columns=SRC_COLS).to_parquet(sp, index=False)
        if st["claims"]:
            with open(cp, "w", encoding="utf-8") as fh:
                for cl in st["claims"]:
                    fh.write(json.dumps(cl) + "\n")
        return wp, sp, cp

    def commit_batch(force: bool = False, reason: str = ""):
        """One HF commit with pending wave tars + pieces parquet + claims jsonl."""
        ptars = st["pending_tars"]
        if not force and not ptars:
            return
        wp, sp, cp = write_local_files()
        ops = []
        for pt in ptars:
            ops.append(CommitOperationAdd(path_in_repo=pt["path_in_repo"], path_or_fileobj=str(pt["path"])))
        if st["waves"] or st["sources"]:
            ops.append(CommitOperationAdd(path_in_repo=pieces_waves_repo, path_or_fileobj=str(wp)))
            ops.append(CommitOperationAdd(path_in_repo=pieces_sources_repo, path_or_fileobj=str(sp)))
        if st["claims"]:
            ops.append(CommitOperationAdd(path_in_repo=claims_path_repo, path_or_fileobj=str(cp)))
        if not ops:
            return
        msg = (f"P2: {run_id} s{args.shard} {reason}: {len(ptars)} waves, "
               f"{sum(w['hours'] for w in st['waves']):.2f} h total, {len(st['claims'])} claimed")
        last = ""
        for attempt in range(6):
            try:
                API.create_commit(repo_id=REPO, repo_type="dataset", operations=ops, commit_message=msg)
                break
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:200]}"
                log("commit failed:", last)
                time.sleep(min(120, 15 * (attempt + 1)) + attempt * 5)
        else:
            raise IOError(f"commit_batch failed after retries: {last}")
        if ptars:
            try:
                info = API.get_paths_info(repo_id=REPO, paths=[p["path_in_repo"] for p in ptars], repo_type="dataset")
                got = sum((x.size or 0) for x in info)
                want = sum(p["bytes"] for p in ptars)
                if got != want:
                    log(f"WARN: remote size {got} != local {want} for batch")
            except Exception as e:
                log("size verify failed (non-fatal):", type(e).__name__)
            for p in ptars:
                Path(p["path"]).unlink(missing_ok=True)
        st["pending_tars"] = []
        st["last_commit"] = time.time()
        log(f"commit OK: {msg}")

    def flush_wave(force: bool = False):
        if not st["pool_files"]:
            return
        if not force and len(st["pool_files"]) < 5:
            return
        pfiles = st["pool_files"]
        pool_name = pfiles[0]["pool"]
        wid = f"gh-{run_id}-s{args.shard}-{st['wave_k']}"
        created = now()
        tar_path = tar_dir / f"{wid}.tar"
        with tarfile.open(tar_path, "w") as tf:
            for pf in pfiles:
                tf.add(pf["flac"], arcname=f"{pf['tid']}.flac")
                tf.add(pf["json"], arcname=f"{pf['tid']}.json")
        b = tar_path.stat().st_size
        sha = sha256_file(tar_path)
        hours = sum(pf["duration"] for pf in pfiles) / 3600.0
        path_in_repo = f"raw/{pool_name}/{wid}.tar"
        st["pending_tars"].append({"path": str(tar_path), "path_in_repo": path_in_repo, "bytes": b, "wid": wid})
        st["waves"].append({"wave_id": wid, "pool": pool_name, "path": path_in_repo, "n_tracks": len(pfiles),
                            "hours": round(hours, 4), "bytes": b, "sha256": sha, "status": "uploaded",
                            "created_at": created, "uploaded_at": now()})
        for pf in pfiles:
            rec = dict(pf["srec"])
            rec["wave_id"] = wid
            st["sources"].append(rec)
            Path(pf["flac"]).unlink(missing_ok=True)
            Path(pf["json"]).unlink(missing_ok=True)
        st["pool_files"] = []
        st["pool_bytes"] = 0
        st["pool_hours"] = 0.0
        st["wave_k"] += 1
        log(f"built wave {wid} pool={pool_name}: {len(pfiles)} tracks {hours:.2f} h {b/1e9:.2f} GB (pending tars={len(st['pending_tars'])})")
        if len(st["pending_tars"]) >= BATCH_WAVES or (time.time() - st["last_commit"]) > BATCH_MINUTES * 60:
            commit_batch(reason="wave-batch")

    def time_left():
        return budget - (time.time() - t0)

    n_items = 0
    n_files = 0
    n_dl = 0
    n_passed = 0
    skip_counts = {}
    margin = min(420.0, max(30.0, budget * 0.15))
    exe = ThreadPoolExecutor(max_workers=args.threads)
    try:
        for _, row in cand.iterrows():
            if time_left() < margin:
                log("time budget reached")
                break
            if args.items and n_items >= args.items:
                log("item limit reached")
                break
            ident = row["identifier"]
            pool_name = row["pool"]
            res = {"item": ident, "status": "error", "tracks": 0, "passed": 0, "hours": 0.0, "ts": now()}
            ti = time.time()
            try:
                meta = ia_metadata(ident)
                flacs = item_flacs(meta)
                res["tracks"] = len(flacs)
                futs = [exe.submit(process_file, ident, pool_name, f, dl_dir, pool_dir, seq_lock, seq_box, run_id, args.shard)
                        for f in flacs]
                for fut in as_completed(futs):
                    r = fut.result()
                    n_files += 1
                    if r.get("t"):
                        n_dl += 1
                    if r["skip"]:
                        key = r["skip"][:30]
                        skip_counts[key] = skip_counts.get(key, 0) + 1
                        log(f"  skip {ident[:28]} {r.get('name','')[:36]} -> {r['skip']} | t={r.get('t')}s | {r.get('err','')}")
                    if r["passed"]:
                        rec = r["rec"]
                        rec["flac"] = Path(rec["flac"])
                        rec["json"] = Path(rec["json"])
                        st["pool_files"].append(rec)
                        st["pool_bytes"] += rec["bytes"]
                        st["pool_hours"] += rec["duration"] / 3600.0
                        res["passed"] += 1
                        res["hours"] = round(res["hours"] + rec["duration"] / 3600.0, 4)
                        n_passed += 1
                        if (st["pool_bytes"] >= args.wave_bytes or len(st["pool_files"]) >= WAVE_MAX_TRACKS
                                or st["pool_hours"] >= WAVE_TARGET_HOURS):
                            flush_wave()
                res["status"] = "done"
            except Exception as e:
                res["error"] = f"{type(e).__name__}: {str(e)[:160]}"
                log("item fail", ident, res["error"])
            st["claims"].append(res)
            n_items += 1
            if (time.time() - st["last_commit"]) > BATCH_MINUTES * 60:
                commit_batch(reason="time")
            el = time.time() - t0
            log(f"item {ident} [{pool_name}] files={res['tracks']} passed={res['passed']} h={res['hours']:.2f} "
                f"took={time.time()-ti:.0f}s | items={n_items} files={n_files} dl={n_dl} passed={n_passed} "
                f"waves={st['wave_k']} up_h={sum(w['hours'] for w in st['waves']):.2f} elapsed={el/60:.1f}m skips={skip_counts}")
    finally:
        exe.shutdown(wait=False, cancel_futures=True)

    flush_wave(force=True)
    commit_batch(force=True, reason="final")
    total_h = sum(w["hours"] for w in st["waves"])
    el = time.time() - t0
    log(f"DONE shard {args.shard}: items={n_items} files={n_files} dl={n_dl} passed={n_passed} "
        f"waves={len(st['waves'])} hours={total_h:.2f} elapsed={el/60:.1f}m skips={skip_counts}")


if __name__ == "__main__":
    main()

"""ffprobe helpers: cheap container-level audio info (no decoding)."""
from __future__ import annotations

import json
import subprocess


def ffprobe_info(path: str) -> dict:
    """Return audio stream + format facts for `path`. Raises ValueError if no audio stream."""
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError(f"ffprobe failed: {p.stderr.strip()[:300]}")
    j = json.loads(p.stdout or "{}")
    streams = [s for s in j.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise ValueError("no audio stream")
    st = streams[0]
    fmt = j.get("format", {})
    bit_rate = st.get("bit_rate") or fmt.get("bit_rate") or 0
    duration = fmt.get("duration") or st.get("duration") or 0
    return {
        "codec": st.get("codec_name"),
        "profile": st.get("profile"),
        "sample_rate": int(st.get("sample_rate") or 0),
        "channels": int(st.get("channels") or 0),
        "channel_layout": st.get("channel_layout"),
        "bits_per_raw_sample": st.get("bits_per_raw_sample"),
        "bit_rate": int(float(bit_rate or 0)),
        "duration": float(duration or 0),
        "format_name": fmt.get("format_name"),
        "size": int(float(fmt.get("size") or 0)),
    }


def decode_pcm(path: str, sample_rate: int, channels: int = 2, max_seconds: float | None = None):
    """Decode to float32 numpy array shaped (n_samples, channels) at the given native rate.

    No resampling is performed when `sample_rate` equals the file's own rate.
    """
    import numpy as np

    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", path,
        "-map", "0:a:0", "-vn", "-sn", "-dn",
    ]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += [
        "-ac", str(channels), "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise ValueError(f"ffmpeg decode failed: {p.stderr.decode('utf-8', 'replace')[:300]}")
    x = np.frombuffer(p.stdout, dtype=np.float32)
    if channels > 1:
        x = x[: (len(x) // channels) * channels].reshape(-1, channels)
    return x

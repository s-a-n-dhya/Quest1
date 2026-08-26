"""OK.ru media resolution, chunked audio download, and local caching."""
import os
import subprocess
import tempfile
import time
import yt_dlp

import state
from config import (
    SAMPLE_RATE, CHANNELS, OKRU_EXTRACT_RETRIES,
    OKRU_CHUNK_RETRIES, OKRU_SEQUENTIAL_CHUNKS,
)


def yt_dlp_extract_with_retries(url, format_spec, max_retries=OKRU_EXTRACT_RETRIES):
    options = {
        "format": format_spec,
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
    }

    last_exception = None
    for attempt in range(1, max_retries + 1):
        print(
            f"\nResolving OK.ru URL (format={format_spec}), "
            f"attempt {attempt}/{max_retries}..."
        )
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                return ydl.extract_info(url, download=False)
        except Exception as e:
            last_exception = e
            print("Resolve attempt failed:", type(e).__name__, repr(e))
            time.sleep(2 * attempt)

    raise RuntimeError(
        f"Could not resolve OK.ru URL for format '{format_spec}' "
        f"after {max_retries} attempts."
    ) from last_exception


def _download_okru_audio_chunk(media_url, headers, start, length, output_path):
    header_lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items())

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-tls_verify", "0",
    ]
    if header_lines:
        cmd += ["-headers", header_lines]

    cmd += ["-ss", str(start), "-i", media_url]
    if length is not None:
        cmd += ["-t", str(length)]

    cmd += [
        "-vn", "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS),
        "-c:a", "pcm_s16le", output_path,
    ]

    result = subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, timeout=300,
    )

    if (
        result.returncode == 0
        and os.path.exists(output_path)
        and os.path.getsize(output_path) > 44
    ):
        return output_path

    raise RuntimeError(f"ffmpeg failed for chunk [{start:.1f}s]:\n{result.stderr}")


def _download_okru_chunk_with_fresh_url(url, start, length, output_path):
    last_error = None

    for attempt in range(1, OKRU_CHUNK_RETRIES + 1):
        try:
            info = yt_dlp_extract_with_retries(url, "bestaudio/best")
            return _download_okru_audio_chunk(
                info["url"], info.get("http_headers", {}) or {},
                start, length, output_path,
            )
        except Exception as e:
            last_error = e
            print(
                f"    chunk [{start:.1f}s] attempt "
                f"{attempt}/{OKRU_CHUNK_RETRIES} failed: {e}"
            )
            time.sleep(3 * attempt)

    raise RuntimeError(
        f"Chunk [{start:.1f}s +{length}] failed after "
        f"{OKRU_CHUNK_RETRIES} attempts."
    ) from last_error


def download_okru_audio(url):
    if state.OKRU_LOCAL_AUDIO is not None and os.path.exists(state.OKRU_LOCAL_AUDIO):
        return state.OKRU_LOCAL_AUDIO, state.OKRU_DURATION

    print("\n----------------------------------------")
    print("OK.ru AUDIO DOWNLOAD (sequential chunks)")
    print("----------------------------------------")

    info = yt_dlp_extract_with_retries(url, "bestaudio/best")
    duration = info.get("duration")
    temp_dir = tempfile.mkdtemp(prefix="okru_audio_")

    if not duration or duration <= 0:
        print("\nDuration unknown — downloading as a single piece.")
        output_path = os.path.join(temp_dir, "audio_full.wav")
        _download_okru_audio_chunk(
            info["url"], info.get("http_headers", {}) or {},
            0, None, output_path,
        )
        state.OKRU_LOCAL_AUDIO = output_path
        state.OKRU_DURATION = duration
        return output_path, duration

    chunk_length = duration / OKRU_SEQUENTIAL_CHUNKS
    chunk_paths = []

    print(
        f"\nDownloading {OKRU_SEQUENTIAL_CHUNKS} chunks ONE AT A TIME "
        "(OK.ru rejects concurrent connections)..."
    )

    for i in range(OKRU_SEQUENTIAL_CHUNKS):
        start = i * chunk_length
        length = chunk_length if i < OKRU_SEQUENTIAL_CHUNKS - 1 else duration - start
        chunk_path = os.path.join(temp_dir, f"chunk_{i:02d}.wav")

        print(f"\nChunk {i + 1}/{OKRU_SEQUENTIAL_CHUNKS}: "
              f"{start:.1f}s -> {start + length:.1f}s")

        _download_okru_chunk_with_fresh_url(url, start, length, chunk_path)
        chunk_paths.append(chunk_path)
        print(f"  Chunk {i + 1} done.")
        time.sleep(1.0)

    print("\nAll audio chunks downloaded. Merging in order...")

    concat_list_path = os.path.join(temp_dir, "concat_list.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for p in chunk_paths:
            escaped = p.replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    merged_path = os.path.join(temp_dir, "audio_merged.wav")
    merge_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", concat_list_path,
        "-c", "copy", merged_path,
    ]
    merge_result = subprocess.run(
        merge_cmd, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, text=True,
    )

    if merge_result.returncode != 0 or not os.path.exists(merged_path):
        print(merge_result.stderr)
        raise RuntimeError("Could not merge OK.ru audio chunks.")

    print("\nOK.ru audio merged successfully:")
    print(merged_path)

    state.OKRU_LOCAL_AUDIO = merged_path
    state.OKRU_DURATION = duration
    return merged_path, duration

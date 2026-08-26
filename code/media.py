"""Audio/video stream access and frame retrieval."""
import subprocess
import cv2
import numpy as np
import yt_dlp

import state
from okru import download_okru_audio, yt_dlp_extract_with_retries
from config import SAMPLE_RATE, CHANNELS


def get_audio_stream(url, start_time=0.0, duration_needed=None):
    if "ok.ru" in url:
        if state.OKRU_LOCAL_AUDIO is not None:
            import os
            if os.path.exists(state.OKRU_LOCAL_AUDIO):
                return "LOCAL_AUDIO:" + state.OKRU_LOCAL_AUDIO, state.OKRU_DURATION

        print("\nOK.ru URL detected.")
        print("No cached audio yet — downloading sequential chunks...")
        audio_path, duration = download_okru_audio(url)
        print("\nOK.ru audio ready:", audio_path)
        return "LOCAL_AUDIO:" + audio_path, duration

    options = {"format": "bestaudio/best", "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)
    return info["url"], info.get("duration")


def resolve_video_url(video_url):
    if "ok.ru" in video_url:
        info = yt_dlp_extract_with_retries(video_url, "bestvideo/best")
        return info["url"]

    options = {"format": "bestvideo/best", "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(video_url, download=False)
    return info["url"]


def get_frame_number(video_url, timestamp):
    print("\nGetting video FPS...")
    try:
        video_stream_url = resolve_video_url(video_url)
    except Exception as e:
        print("Could not resolve video URL for FPS lookup:")
        print(e)
        return None

    cap = cv2.VideoCapture(video_stream_url)
    if not cap.isOpened():
        print("Could not open video stream.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if fps <= 0:
        print("Could not determine FPS.")
        return None

    frame_number = round(timestamp * fps)

    print("\n============================================================")
    print("FRAME INFORMATION")
    print("============================================================")
    print(f"Video FPS       : {fps}")
    print(f"Dialogue time   : {timestamp:.3f}s")
    print(f"Frame number    : {frame_number}")
    print("============================================================")
    return frame_number

def fetch_frame(video_url, timestamp):
    """Fetch one video frame as an OpenCV image without opening a GUI window."""
    video_stream_url = resolve_video_url(video_url)

    ffmpeg_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-tls_verify", "0",
        "-ss", str(timestamp), "-i", video_stream_url,
        "-frames:v", "1", "-vf", "scale=iw:ih,setsar=1",
        "-f", "image2", "-vcodec", "mjpeg", "pipe:1",
    ]

    process = subprocess.Popen(
        ffmpeg_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    frame_data, stderr = process.communicate()
    process.wait()

    if process.returncode != 0 or not frame_data:
        raise RuntimeError(
            "Could not fetch frame: " + stderr.decode(errors="replace")
        )

    frame_array = np.frombuffer(frame_data, dtype=np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)

    if frame is None:
        raise RuntimeError("Could not decode fetched frame.")

    return frame


def fetch_and_display_frame(video_url, timestamp):
    print("\nFetching target frame...")
    try:
        video_stream_url = resolve_video_url(video_url)
    except Exception as e:
        print("\nCould not obtain video stream:")
        print(e)
        return None

    ffmpeg_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-tls_verify", "0",
        "-ss", str(timestamp), "-i", video_stream_url,
        "-frames:v", "1", "-vf", "scale=iw:ih,setsar=1",
        "-f", "image2", "-vcodec", "mjpeg", "pipe:1",
    ]

    process = subprocess.Popen(
        ffmpeg_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    frame_data, _ = process.communicate()
    process.wait()

    if not frame_data:
        print("Could not fetch frame.")
        return None

    frame_array = np.frombuffer(frame_data, dtype=np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)

    if frame is None:
        print("Could not decode frame.")
        return None

    print("\n============================================================")
    print("TARGET FRAME")
    print("============================================================")
    print(f"Timestamp       : {timestamp:.3f}s")
    print(f"Frame resolution: {frame.shape[1]}x{frame.shape[0]}")
    print("Displaying frame...")
    print("Press any key on the image window to close.")
    print("============================================================")

    screen_width, screen_height = 1200, 675
    height, width = frame.shape[:2]
    scale = min(screen_width / width, screen_height / height)
    display_frame = cv2.resize(
        frame, (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )

    cv2.namedWindow("Target Frame", cv2.WINDOW_NORMAL)
    cv2.imshow("Target Frame", display_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return frame

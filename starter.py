import subprocess
import yt_dlp
import numpy as np
import torch
import time
import re
import cv2

from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)


# ============================================================
# CONFIG
# ============================================================

VIDEO_URL = "https://www.youtube.com/watch?v=abckzfkg4zI&pp=ygUibXkgbWluZCByZWJlbHMgYXQgc3RhZ25hdGlvbiBzY2VuZQ%3D%3D"

MODEL_ID = "openai/whisper-large-v3-turbo"

SAMPLE_RATE = 16000
CHANNELS = 1
BYTES_PER_SAMPLE = 2

# Normal transcription window
WINDOW_SECONDS = 10

# Maximum reconnect attempts
MAX_RECONNECTS = 20


# ============================================================
# DIALOGUE TO FIND
# ============================================================

TARGET_DIALOGUE = "i crave mental exultation"

# How many seconds to retrieve starting from the dialogue
RETRIEVE_SECONDS = 5

# Initial buffer before searching for the dialogue.
# We keep this much previous audio available so that
# the target can be detected even if it occurs near a
# chunk boundary.
SEARCH_BUFFER_SECONDS = 5


# ============================================================
# LOAD WHISPER
# ============================================================

print("Loading Whisper large-v3-turbo...")

device = "cuda:0" if torch.cuda.is_available() else "cpu"

if torch.cuda.is_available():

    dtype = torch.float16

    print(
        "Using GPU:",
        torch.cuda.get_device_name(0)
    )

else:

    dtype = torch.float32

    print("CUDA not available. Using CPU.")


model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True,
)

model.to(device)

processor = AutoProcessor.from_pretrained(
    MODEL_ID
)


whisper_pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=dtype,
    device=device,
)

print("Whisper loaded!")


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_text(text):

    """
    Makes dialogue matching insensitive to:

    - uppercase/lowercase
    - punctuation
    - extra spaces
    - apostrophes
    """

    text = text.lower()

    # Remove punctuation
    text = re.sub(r"[^\w\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


NORMALIZED_TARGET = normalize_text(
    TARGET_DIALOGUE
)


# ============================================================
# GET FRESH YOUTUBE AUDIO STREAM
# ============================================================

def get_audio_stream(url):

    options = {
        "format": "best",
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:

        info = ydl.extract_info(
            url,
            download=False
        )

        return (
            info["url"],
            info.get("duration")
        )


# ============================================================
# TRANSCRIBE AUDIO
# ============================================================

def transcribe_audio(
    raw_audio,
    start_time,
    actual_duration=None
):

    audio = np.frombuffer(
        raw_audio,
        dtype=np.int16
    ).astype(np.float32)

    audio /= 32768.0

    if actual_duration is None:

        actual_duration = (
            len(raw_audio)
            / (
                SAMPLE_RATE
                * CHANNELS
                * BYTES_PER_SAMPLE
            )
        )

    end_time = (
        start_time
        + actual_duration
    )

    print(
        f"\nTranscribing "
        f"{start_time:.1f}s → "
        f"{end_time:.1f}s..."
    )

    result = whisper_pipe(
        audio,
        return_timestamps=True,
        generate_kwargs={
            "language": "en",
            "task": "transcribe",
        },
    )

    return result


# ============================================================
# FIND TARGET DIALOGUE
# ============================================================

def find_target_in_result(
    result,
    window_start
):

    """
    Search Whisper output for TARGET_DIALOGUE.

    Matching is:

    case-insensitive
    punctuation-insensitive
    whitespace-insensitive
    """

    chunks = result.get(
        "chunks",
        []
    )

    # --------------------------------------------------------
    # First search individual Whisper chunks
    # --------------------------------------------------------

    for chunk in chunks:

        chunk_text = chunk.get(
            "text",
            ""
        ).strip()

        if not chunk_text:
            continue

        normalized = normalize_text(
            chunk_text
        )

        if NORMALIZED_TARGET in normalized:

            timestamp = chunk.get(
                "timestamp"
            )

            if timestamp:

                relative_start = timestamp[0]

                if relative_start is not None:

                    absolute_start = (
                        window_start
                        + relative_start
                    )

                    return absolute_start

    # --------------------------------------------------------
    # If target is split across multiple Whisper chunks,
    # search the complete transcription.
    # --------------------------------------------------------

    full_text = result.get(
        "text",
        ""
    )

    normalized_full = normalize_text(
        full_text
    )

    if NORMALIZED_TARGET in normalized_full:

        # We know the dialogue is inside this window,
        # but we don't have an exact timestamp from
        # the combined text.
        #
        # Use the beginning of the window as a safe
        # fallback.
        return window_start

    return None


# ============================================================
# PRINT RESULT
# ============================================================

def print_result(
    result,
    start_time
):

    text = result.get(
        "text",
        ""
    ).strip()

    if text:

        print(
            f"\n[{start_time:.1f}s]"
        )

        print(text)

    chunks = result.get(
        "chunks",
        []
    )

    for chunk in chunks:

        chunk_text = chunk.get(
            "text",
            ""
        ).strip()

        timestamp = chunk.get(
            "timestamp"
        )

        if (
            not chunk_text
            or not timestamp
        ):
            continue

        start = timestamp[0]
        end = timestamp[1]

        if start is not None:

            start += start_time

        if end is not None:

            end += start_time

        if (
            start is not None
            and end is not None
        ):

            print(
                f"   {start:.2f}s → "
                f"{end:.2f}s : "
                f"{chunk_text}"
            )


# ============================================================
# STREAM + SEARCH
# ============================================================

def stream_and_find(url):

    bytes_per_second = (
        SAMPLE_RATE
        * CHANNELS
        * BYTES_PER_SAMPLE
    )

    window_size = (
        bytes_per_second
        * WINDOW_SECONDS
    )

    # --------------------------------------------------------
    # We maintain our current video position.
    # --------------------------------------------------------

    processed_seconds = 0.0

    reconnect_count = 0

    # --------------------------------------------------------
    # Once target is found, stop normal transcription.
    # --------------------------------------------------------

    target_found = False

    target_time = None

    while reconnect_count <= MAX_RECONNECTS:

        print("\n========================================")
        print(
            f"Starting stream at "
            f"{processed_seconds:.1f}s"
        )
        print("========================================")

        # ====================================================
        # GET FRESH STREAM
        # ====================================================

        try:

            stream_url, duration = (
                get_audio_stream(url)
            )

            print(
                "Fresh audio stream obtained!"
            )

            if duration:

                print(
                    f"Video duration: "
                    f"{duration:.1f}s"
                )

        except Exception as e:

            print(
                "Could not get audio stream:"
            )

            print(e)

            reconnect_count += 1

            time.sleep(2)

            continue


        # ====================================================
        # IMPORTANT:
        # If we are already at the end, stop.
        # ====================================================

        if duration:

            if processed_seconds >= duration - 0.5:

                print(
                    "\nReached end of video."
                )

                break


        # ====================================================
        # START FFMPEG
        # ====================================================

        process = subprocess.Popen(
            [
                "ffmpeg",

                "-ss",
                str(processed_seconds),

                "-i",
                stream_url,

                "-ar",
                str(SAMPLE_RATE),

                "-ac",
                str(CHANNELS),

                "-f",
                "s16le",

                "pipe:1",
            ],

            stdout=subprocess.PIPE,

            stderr=subprocess.DEVNULL,

            bufsize=10**8,

        )


        audio_buffer = b""


        # ====================================================
        # READ STREAM
        # ====================================================

        while True:

            data = process.stdout.read(
                32000
            )

            if not data:

                break

            audio_buffer += data


            # =================================================
            # PROCESS COMPLETE 10-SECOND WINDOWS
            # =================================================

            while len(audio_buffer) >= window_size:

                raw_audio = (
                    audio_buffer[
                        :window_size
                    ]
                )

                audio_buffer = (
                    audio_buffer[
                        window_size:
                    ]
                )


                # ------------------------------------------------
                # Transcribe
                # ------------------------------------------------

                result = transcribe_audio(
                    raw_audio,
                    processed_seconds,
                    WINDOW_SECONDS
                )


                # ------------------------------------------------
                # Print transcript
                # ------------------------------------------------

                print_result(
                    result,
                    processed_seconds
                )


                # =================================================
                # SEARCH FOR TARGET
                # =================================================

                found_time = (
                    find_target_in_result(
                        result,
                        processed_seconds
                    )
                )


                if found_time is not None:

                    target_found = True

                    target_time = (
                        found_time
                    )

                    print(
                        "\n"
                        + "=" * 60
                    )

                    print(
                        "TARGET DIALOGUE FOUND!"
                    )

                    print(
                        f"Dialogue: "
                        f'"{TARGET_DIALOGUE}"'
                    )

                    print(
                        f"Starts approximately at: "
                        f"{target_time:.2f}s"
                    )

                    print(
                        "=" * 60
                    )

                    # Stop reading the stream.
                    process.kill()

                    break


                processed_seconds += (
                    WINDOW_SECONDS
                )


            # =================================================
            # TARGET FOUND
            # =================================================

            if target_found:

                break


        # ====================================================
        # STOP FFMPEG
        # ====================================================

        process.wait()


        # ====================================================
        # TARGET FOUND
        # ====================================================

        if target_found:

            break


        # ====================================================
        # STREAM STOPPED
        # ====================================================

        print(
            "\n----------------------------------------"
        )

        print(
            f"Stream stopped at "
            f"{processed_seconds:.1f}s"
        )

        print(
            "----------------------------------------"
        )


        # ====================================================
        # FINAL PART OF VIDEO
        # ====================================================

        if duration:

            remaining_video = (
                duration
                - processed_seconds
            )

            # ------------------------------------------------
            # If only a small amount remains, process it.
            # ------------------------------------------------

            if (
                remaining_video > 0
                and remaining_video <= WINDOW_SECONDS
            ):

                if len(audio_buffer) > 0:

                    actual_seconds = (
                        len(audio_buffer)
                        / bytes_per_second
                    )

                    print(
                        f"\nProcessing final "
                        f"{actual_seconds:.2f}s..."
                    )

                    result = transcribe_audio(
                        audio_buffer,
                        processed_seconds,
                        actual_seconds
                    )

                    print_result(
                        result,
                        processed_seconds
                    )


                    # --------------------------------------------
                    # Search target in final chunk
                    # --------------------------------------------

                    found_time = (
                        find_target_in_result(
                            result,
                            processed_seconds
                        )
                    )

                    if found_time is not None:

                        target_found = True

                        target_time = (
                            found_time
                        )

                break


        # ====================================================
        # STREAM DIED UNEXPECTEDLY
        # ====================================================

        reconnect_count += 1

        print(
            "\nStream ended unexpectedly."
        )

        print(
            "Getting a fresh stream URL..."
        )

        print(
            f"Reconnect attempt "
            f"{reconnect_count}/"
            f"{MAX_RECONNECTS}"
        )

        time.sleep(1)


    # ========================================================
    # TARGET WAS FOUND
    # ========================================================

    if not target_found:

        print(
            "\nTarget dialogue was not found."
        )

        print(
            "================================"
        )

        return None


    # ========================================================
    # RETRIEVE 5 SECONDS STARTING FROM
    # TARGET
    # ========================================================

    print(
        "\n"
        + "=" * 60
    )

    print(
        "RETRIEVING 5 SECONDS FROM DIALOGUE"
    )

    print(
        "=" * 60
    )

    print(
        f"Target starts at "
        f"{target_time:.2f}s"
    )

    print(
        f"Retrieval range: "
        f"{target_time:.2f}s → "
        f"{target_time + RETRIEVE_SECONDS:.2f}s"
    )


    # ========================================================
    # IMPORTANT
    # ========================================================
    #
    # We DO NOT download the video.
    #
    # We obtain a fresh YouTube stream URL and tell
    # FFmpeg to seek directly to the target.
    #
    # Therefore only the required audio is streamed.
    # ========================================================

    try:

        stream_url, duration = (
            get_audio_stream(url)
        )

        retrieve_process = subprocess.Popen(
            [
                "ffmpeg",

                "-ss",
                str(target_time),

                "-i",
                stream_url,

                "-t",
                str(RETRIEVE_SECONDS),

                "-ar",
                str(SAMPLE_RATE),

                "-ac",
                str(CHANNELS),

                "-f",
                "s16le",

                "pipe:1",
            ],

            stdout=subprocess.PIPE,

            stderr=subprocess.DEVNULL,

            bufsize=10**8,
        )


        retrieve_size = (
            bytes_per_second
            * RETRIEVE_SECONDS
        )

        retrieved_audio = b""


        while (
            len(retrieved_audio)
            < retrieve_size
        ):

            data = (
                retrieve_process.stdout.read(
                    32000
                )
            )

            if not data:

                break

            retrieved_audio += data


        retrieve_process.wait()


        # ====================================================
        # TRANSCRIBE THE 5 SECOND RETRIEVAL
        # ====================================================

        actual_seconds = (
            len(retrieved_audio)
            / bytes_per_second
        )

        if actual_seconds > 0:

            print(
                f"\nRetrieved "
                f"{actual_seconds:.2f}s"
            )

            result = transcribe_audio(
                retrieved_audio,
                target_time,
                actual_seconds
            )

            print(
                "\n"
                + "=" * 60
            )

            print(
                "5-SECOND RETRIEVAL"
            )

            print(
                "=" * 60
            )

            print_result(
                result,
                target_time
            )


    except Exception as e:

        print(
            "\nCould not retrieve "
            "target audio:"
        )

        print(e)


    # ========================================================
    # DONE
    # ========================================================

    print(
        "\n"
        + "=" * 60
    )

    print(
        "DONE"
    )

    print(
        f"Target dialogue starts at "
        f"approximately {target_time:.2f}s"
    )

    print(
        f"Retrieved "
        f"{RETRIEVE_SECONDS} seconds."
    )

    print(
        "=" * 60
    )

    # ========================================================
    # FIX: RETURN TARGET TIME
    # ========================================================

    return target_time


# ============================================================
# GET FRAME NUMBER
# ============================================================

def get_frame_number(video_url, timestamp):
    """
    Get FPS and calculate the frame number corresponding
    to the given timestamp.
    """

    print("\nGetting video FPS...")

    # Get the actual video stream URL
    options = {
        "format": "bestvideo/best",
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(
            video_url,
            download=False
        )
        video_stream_url = info["url"]

    # Open video stream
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

# ============================================================
# FETCH AND DISPLAY FRAME
# ============================================================

# ============================================================
# FETCH AND DISPLAY FRAME
# ============================================================

def fetch_and_display_frame(video_url, timestamp):
    """
    Fetch and display the video frame corresponding
    to the given timestamp.
    """

    print("\nFetching target frame...")

    # Get the actual video stream URL
    options = {
        "format": "bestvideo/best",
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:

        info = ydl.extract_info(
            video_url,
            download=False
        )

        video_stream_url = info["url"]

    # --------------------------------------------------------
    # Use FFmpeg to seek directly to the target timestamp.
    #
    # scale=iw:ih keeps the original frame dimensions.
    # setsar=1 removes any non-square pixel aspect ratio
    # that can make the frame appear incorrectly cropped.
    # --------------------------------------------------------

    process = subprocess.Popen(
        [
            "ffmpeg",

            "-ss",
            str(timestamp),

            "-i",
            video_stream_url,

            "-frames:v",
            "1",

            "-vf",
            "scale=iw:ih,setsar=1",

            "-f",
            "image2",

            "-vcodec",
            "mjpeg",

            "pipe:1",
        ],

        stdout=subprocess.PIPE,

        stderr=subprocess.DEVNULL,
    )

    frame_data, _ = process.communicate()

    process.wait()

    if not frame_data:

        print("Could not fetch frame.")

        return None

    # --------------------------------------------------------
    # Convert JPEG bytes into OpenCV image
    # --------------------------------------------------------

    frame_array = np.frombuffer(
        frame_data,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        frame_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:

        print("Could not decode frame.")

        return None

    # --------------------------------------------------------
    # Display frame
    # --------------------------------------------------------

    print("\n============================================================")
    print("TARGET FRAME")
    print("============================================================")
    print(f"Timestamp       : {timestamp:.3f}s")
    print(
        f"Frame resolution: "
        f"{frame.shape[1]}x{frame.shape[0]}"
    )
    print("Displaying frame...")
    print("Press any key on the image window to close.")
    print("============================================================")

    # --------------------------------------------------------
# Display frame while fitting it to the screen
# --------------------------------------------------------

    display_frame = frame.copy()

    screen_width = 1200
    screen_height = 675

    height, width = display_frame.shape[:2]

    scale = min(
        screen_width / width,
        screen_height / height
)

    new_width = int(width * scale)
    new_height = int(height * scale)

    display_frame = cv2.resize(
        display_frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
)

    cv2.namedWindow(
        "Target Frame",
        cv2.WINDOW_NORMAL
)

    cv2.imshow(
        "Target Frame",
        display_frame
)

    cv2.waitKey(0)

    cv2.destroyAllWindows()

    return frame

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    # FIX: stream_and_find() returns target_time
    target_time = stream_and_find(VIDEO_URL)

    # FIX: only calculate frame if target was found
    if target_time is not None:

        frame_number = get_frame_number(
            VIDEO_URL,
            target_time
        )

        # Fetch and display the target frame
        frame = fetch_and_display_frame(
            VIDEO_URL,
            target_time
        )
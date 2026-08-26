import subprocess
import yt_dlp
import numpy as np
import torch
import time
import re
import cv2
import tempfile
import os

from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)


# ============================================================
# CONFIG
# ============================================================

VIDEO_URL = "https://ok.ru/video/248244667877"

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

TARGET_DIALOGUE = "my mind rebels at stagnation"

# How many seconds to retrieve starting from the dialogue
RETRIEVE_SECONDS = 5

# Initial buffer before searching for the dialogue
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

    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


NORMALIZED_TARGET = normalize_text(
    TARGET_DIALOGUE
)


# ============================================================
# GET AUDIO STREAM
# ============================================================

def get_audio_stream(url):

    options = {
        "format": "140",
        "quiet": True,
        "no_warnings": True,
    }

    try:

        with yt_dlp.YoutubeDL(options) as ydl:

            info = ydl.extract_info(
                url,
                download=False
            )

            return (
                info["url"],
                info.get("duration")
            )

    except Exception as e:

        # ----------------------------------------------------
        # FALLBACK ONLY FOR OK.RU
        # ----------------------------------------------------

        if "ok.ru" not in url:

            raise

        print(
            "\nNormal stream extraction failed."
        )

        print(
            "OK.ru detected."
        )

        print(
            "Using OK.ru audio-download fallback..."
        )

        return get_okru_audio_stream(url)


# ============================================================
# OK.RU AUDIO FALLBACK
# ============================================================

def get_okru_audio_stream(url):

    """
    OK.ru fallback.

    Downloads the OK.ru audio using yt-dlp
    and returns a local WAV file.

    This is used ONLY when normal stream
    extraction fails for an OK.ru URL.
    """

    temp_dir = tempfile.mkdtemp(
        prefix="okru_audio_"
    )

    output_template = os.path.join(
        temp_dir,
        "audio.%(ext)s"
    )

    command = [
        "yt-dlp",

        "--no-check-certificates",

        "-f",
        "hd",

        "-x",

        "--audio-format",
        "wav",

        "-o",
        output_template,

        url,
    ]

    print(
        "\nDownloading OK.ru audio..."
    )

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        print(
            "\nyt-dlp failed:"
        )

        print(
            result.stderr
        )

        raise RuntimeError(
            "Could not download OK.ru audio."
        )

    wav_file = os.path.join(
        temp_dir,
        "audio.wav"
    )

    if not os.path.exists(wav_file):

        raise RuntimeError(
            "yt-dlp completed but audio "
            "file was not found."
        )

    print(
        "\nOK.ru audio downloaded:"
    )

    print(
        wav_file
    )

    # Special marker so stream_and_find()
    # knows this is a local file.

    return (
        "LOCAL_AUDIO:" + wav_file,
        None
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

    - case-insensitive
    - punctuation-insensitive
    - whitespace-insensitive
    """

    chunks = result.get(
        "chunks",
        []
    )

    # --------------------------------------------------------
    # Search individual Whisper chunks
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
    # Search complete transcription
    # --------------------------------------------------------

    full_text = result.get(
        "text",
        ""
    )

    normalized_full = normalize_text(
        full_text
    )

    if NORMALIZED_TARGET in normalized_full:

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

        print(
            text
        )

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

    processed_seconds = 0.0

    reconnect_count = 0

    target_found = False

    target_time = None

    while reconnect_count <= MAX_RECONNECTS:

        print(
            "\n========================================"
        )

        print(
            f"Starting stream at "
            f"{processed_seconds:.1f}s"
        )

        print(
            "========================================"
        )

        # ====================================================
        # GET STREAM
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

            print(
                type(e).__name__
            )

            print(
                repr(e)
            )

            reconnect_count += 1

            time.sleep(2)

            continue


        # ====================================================
        # CHECK END OF VIDEO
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

        if stream_url.startswith(
            "LOCAL_AUDIO:"
        ):

            # ------------------------------------------------
            # OK.ru fallback
            #
            # yt-dlp downloaded the complete audio.
            # FFmpeg now reads the local WAV file.
            # ------------------------------------------------

            local_audio_file = (
                stream_url.replace(
                    "LOCAL_AUDIO:",
                    "",
                    1
                )
            )

            print(
                "\nUsing downloaded OK.ru audio:"
            )

            print(
                local_audio_file
            )

            process = subprocess.Popen(
                [
                    "ffmpeg",

                    "-ss",
                    str(processed_seconds),

                    "-i",
                    local_audio_file,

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

        else:

            # ------------------------------------------------
            # EXISTING STREAMING CODE
            #
            # YouTube / other sites remain unchanged.
            # ------------------------------------------------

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
                # TRANSCRIBE
                # ------------------------------------------------

                result = transcribe_audio(
                    raw_audio,
                    processed_seconds,
                    WINDOW_SECONDS
                )


                # ------------------------------------------------
                # PRINT TRANSCRIPT
                # ------------------------------------------------

                print_result(
                    result,
                    processed_seconds
                )


                # =================================================
                # SEARCH TARGET
                # =================================================

                found_time = (
                    find_target_in_result(
                        result,
                        processed_seconds
                    )
                )


                if found_time is not None:

                    target_found = True

                    target_time = found_time

                    print(
                        "\n"
                        + "=" * 60
                    )

                    print(
                        "TARGET DIALOGUE FOUND!"
                    )

                    print(
                        f'Dialogue: '
                        f'"{TARGET_DIALOGUE}"'
                    )

                    print(
                        f"Starts approximately at: "
                        f"{target_time:.2f}s"
                    )

                    print(
                        "=" * 60
                    )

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


                    found_time = (
                        find_target_in_result(
                            result,
                            processed_seconds
                        )
                    )

                    if found_time is not None:

                        target_found = True

                        target_time = found_time

                break


        # ====================================================
        # STREAM DIED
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
    # TARGET NOT FOUND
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
    # RETRIEVE 5 SECONDS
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
    # RETRIEVE AUDIO
    # ========================================================

    try:

        stream_url, duration = (
            get_audio_stream(url)
        )


        # ----------------------------------------------------
        # Handle local OK.ru fallback
        # ----------------------------------------------------

        if stream_url.startswith(
            "LOCAL_AUDIO:"
        ):

            local_audio_file = (
                stream_url.replace(
                    "LOCAL_AUDIO:",
                    "",
                    1
                )
            )

            retrieve_input = local_audio_file

        else:

            retrieve_input = stream_url


        retrieve_process = subprocess.Popen(
            [
                "ffmpeg",

                "-ss",
                str(target_time),

                "-i",
                retrieve_input,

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
        # TRANSCRIBE 5-SECOND RETRIEVAL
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

        print(
            e
        )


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

    return target_time


# ============================================================
# GET FRAME NUMBER
# ============================================================

def get_frame_number(
    video_url,
    timestamp
):

    """
    Get FPS and calculate the frame number
    corresponding to the given timestamp.
    """

    print(
        "\nGetting video FPS..."
    )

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


    cap = cv2.VideoCapture(
        video_stream_url
    )

    if not cap.isOpened():

        print(
            "Could not open video stream."
        )

        return None


    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    cap.release()


    if fps <= 0:

        print(
            "Could not determine FPS."
        )

        return None


    frame_number = round(
        timestamp * fps
    )


    print(
        "\n============================================================"
    )

    print(
        "FRAME INFORMATION"
    )

    print(
        "============================================================"
    )

    print(
        f"Video FPS       : {fps}"
    )

    print(
        f"Dialogue time   : {timestamp:.3f}s"
    )

    print(
        f"Frame number    : {frame_number}"
    )

    print(
        "============================================================"
    )

    return frame_number


# ============================================================
# FETCH AND DISPLAY FRAME
# ============================================================

def fetch_and_display_frame(
    video_url,
    timestamp
):

    """
    Fetch and display the video frame corresponding
    to the given timestamp.
    """

    print(
        "\nFetching target frame..."
    )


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


    frame_data, _ = (
        process.communicate()
    )

    process.wait()


    if not frame_data:

        print(
            "Could not fetch frame."
        )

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

        print(
            "Could not decode frame."
        )

        return None


    # --------------------------------------------------------
    # Display frame
    # --------------------------------------------------------

    print(
        "\n============================================================"
    )

    print(
        "TARGET FRAME"
    )

    print(
        "============================================================"
    )

    print(
        f"Timestamp       : {timestamp:.3f}s"
    )

    print(
        f"Frame resolution: "
        f"{frame.shape[1]}x{frame.shape[0]}"
    )

    print(
        "Displaying frame..."
    )

    print(
        "Press any key on the image window to close."
    )

    print(
        "============================================================"
    )


    display_frame = frame.copy()


    screen_width = 1200
    screen_height = 675


    height, width = (
        display_frame.shape[:2]
    )


    scale = min(
        screen_width / width,
        screen_height / height
    )


    new_width = int(
        width * scale
    )

    new_height = int(
        height * scale
    )


    display_frame = cv2.resize(
        display_frame,
        (
            new_width,
            new_height
        ),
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

    target_time = stream_and_find(
        VIDEO_URL
    )


    if target_time is not None:

        frame_number = get_frame_number(
            VIDEO_URL,
            target_time
        )


        frame = fetch_and_display_frame(
            VIDEO_URL,
            target_time
        )
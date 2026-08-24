import subprocess
import yt_dlp
import numpy as np
import torch
import time

from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)


# ============================================================
# CONFIG
# ============================================================

VIDEO_URL = "https://www.youtube.com/watch?v=TeVE4TQPEwM&pp=ygUIdGVkIHRhbGs%3D"

MODEL_ID = "openai/whisper-large-v3-turbo"

SAMPLE_RATE = 16000
CHANNELS = 1
BYTES_PER_SAMPLE = 2

WINDOW_SECONDS = 10

# Maximum number of times to reconnect
MAX_RECONNECTS = 20


# ============================================================
# LOAD WHISPER
# ============================================================

print("Loading Whisper large-v3-turbo...")

device = "cuda:0" if torch.cuda.is_available() else "cpu"

if torch.cuda.is_available():
    dtype = torch.float16
    print("Using GPU:", torch.cuda.get_device_name(0))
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

processor = AutoProcessor.from_pretrained(MODEL_ID)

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
# GET FRESH YOUTUBE AUDIO STREAM
# ============================================================

def get_audio_stream(url):

    options = {
        "format": "140",
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:

        info = ydl.extract_info(
            url,
            download=False
        )

        return info["url"], info.get("duration")


# ============================================================
# TRANSCRIBE ONE AUDIO CHUNK
# ============================================================

def transcribe_audio(raw_audio, start_time):

    audio = np.frombuffer(
        raw_audio,
        dtype=np.int16
    ).astype(np.float32)

    audio /= 32768.0

    end_time = start_time + WINDOW_SECONDS

    print(
        f"\nTranscribing "
        f"{start_time:.1f}s → {end_time:.1f}s..."
    )

    result = whisper_pipe(
        audio,
        return_timestamps=True,
        generate_kwargs={
            "language": "en",
            "task": "transcribe",
        },
    )

    text = result.get("text", "").strip()

    if text:

        print(
            f"\n[{start_time:.1f}s - {end_time:.1f}s]"
        )

        print(text)

    # --------------------------------------------------------
    # Print Whisper's smaller timestamps
    # --------------------------------------------------------

    chunks = result.get("chunks", [])

    for chunk in chunks:

        chunk_text = chunk.get("text", "").strip()
        timestamp = chunk.get("timestamp")

        if not chunk_text or not timestamp:
            continue

        start = timestamp[0]
        end = timestamp[1]

        if start is not None:
            start += start_time

        if end is not None:
            end += start_time

        if start is not None and end is not None:

            print(
                f"   {start:.2f}s → "
                f"{end:.2f}s : "
                f"{chunk_text}"
            )


# ============================================================
# STREAM + AUTOMATIC RECONNECT
# ============================================================

def stream_and_transcribe(url):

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
    # This is the important variable.
    #
    # It tells us where we are in the YouTube video.
    # --------------------------------------------------------

    processed_seconds = 0.0

    reconnect_count = 0

    while reconnect_count <= MAX_RECONNECTS:

        print("\n========================================")
        print(
            f"Starting stream at "
            f"{processed_seconds:.1f}s"
        )
        print("========================================")

        # ----------------------------------------------------
        # Get a NEW URL
        # ----------------------------------------------------

        try:

            stream_url, duration = get_audio_stream(url)

            print("Fresh audio stream obtained!")

            if duration:
                print(
                    f"Video duration: "
                    f"{duration:.1f}s"
                )

        except Exception as e:

            print("Could not get audio stream:")
            print(e)

            reconnect_count += 1

            print(
                f"Retrying... "
                f"({reconnect_count}/{MAX_RECONNECTS})"
            )

            time.sleep(2)

            continue


        # ----------------------------------------------------
        # Start FFmpeg
        # ----------------------------------------------------
        #
        # -ss processed_seconds
        #
        # tells FFmpeg:
        #
        # "Start from this timestamp."
        #
        # ----------------------------------------------------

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
        # READ AUDIO
        # ====================================================

        while True:

            data = process.stdout.read(32000)

            if not data:
                break

            audio_buffer += data


            # ------------------------------------------------
            # Process every 10 seconds
            # ------------------------------------------------

            while len(audio_buffer) >= window_size:

                raw_audio = audio_buffer[:window_size]

                audio_buffer = audio_buffer[window_size:]


                # --------------------------------------------
                # Whisper
                # --------------------------------------------

                transcribe_audio(
                    raw_audio,
                    processed_seconds
                )


                # --------------------------------------------
                # Move forward
                # --------------------------------------------

                processed_seconds += WINDOW_SECONDS


        # ====================================================
        # FFmpeg stopped
        # ====================================================

        process.wait()

        print("\n----------------------------------------")
        print(
            f"Stream stopped at "
            f"{processed_seconds:.1f}s"
        )
        print("----------------------------------------")


        # ----------------------------------------------------
        # If the whole video finished, we're done.
        # ----------------------------------------------------

        if duration and processed_seconds >= duration - 2:

            # Process remaining audio if any
            if len(audio_buffer) > 0:

                remaining_seconds = (
                    len(audio_buffer)
                    / bytes_per_second
                )

                print(
                    f"\nTranscribing final "
                    f"{remaining_seconds:.2f}s..."
                )

                audio = np.frombuffer(
                    audio_buffer,
                    dtype=np.int16
                ).astype(np.float32)

                audio /= 32768.0

                result = whisper_pipe(
                    audio,
                    return_timestamps=True,
                    generate_kwargs={
                        "language": "en",
                        "task": "transcribe",
                    },
                )

                text = result.get("text", "").strip()

                if text:
                    print(text)

            break


        # ====================================================
        # STREAM DIED → RECONNECT
        # ====================================================

        reconnect_count += 1

        print(
            f"\nStream ended unexpectedly."
        )

        print(
            f"Getting a fresh stream URL..."
        )

        print(
            f"Reconnect attempt "
            f"{reconnect_count}/{MAX_RECONNECTS}"
        )

        time.sleep(1)


    # ========================================================
    # DONE
    # ========================================================

    print("\n================================")
    print("Transcription complete.")
    print(
        f"Processed approximately "
        f"{processed_seconds:.1f} seconds."
    )
    print("================================")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    stream_and_transcribe(VIDEO_URL)
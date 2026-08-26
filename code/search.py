"""Streaming/search orchestration and target retrieval."""
import subprocess
import time

from config import (
    SAMPLE_RATE, CHANNELS, BYTES_PER_SAMPLE,
    WINDOW_SECONDS, MAX_RECONNECTS,
    TARGET_DIALOGUE, RETRIEVE_SECONDS,
)
from media import get_audio_stream
from output import print_result
from text_utils import find_target_in_result, extract_matching_dialogue, set_target_dialogue
from whisper_engine import transcribe_audio
import state


def stream_and_find(url, target_dialogue=None):
    if target_dialogue is not None:
        set_target_dialogue(target_dialogue)
    state.FOUND_DIALOGUE_TEXT = None
    bytes_per_second = SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE
    window_size = bytes_per_second * WINDOW_SECONDS

    processed_seconds = 0.0
    reconnect_count = 0
    target_found = False
    target_time = None

    while reconnect_count <= MAX_RECONNECTS:
        print("\n========================================")
        print(f"Starting stream at {processed_seconds:.1f}s")
        print("========================================")

        try:
            stream_url, duration = get_audio_stream(
                url, processed_seconds, WINDOW_SECONDS
            )
            print("Fresh audio stream obtained!")
            if duration:
                print(f"Video duration: {duration:.1f}s")
        except Exception as e:
            print("Could not get audio stream:")
            print(type(e).__name__)
            print(repr(e))
            reconnect_count += 1
            time.sleep(2)
            continue

        if duration and processed_seconds >= duration - 0.5:
            print("\nReached end of video.")
            break

        if stream_url.startswith("LOCAL_AUDIO:"):
            local_audio_file = stream_url.replace("LOCAL_AUDIO:", "", 1)
            print("\nUsing cached OK.ru audio:")
            print(local_audio_file)

            process = subprocess.Popen(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-ss", str(processed_seconds), "-i", local_audio_file,
                    "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS),
                    "-f", "s16le", "pipe:1",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=10**8,
            )
        else:
            process = subprocess.Popen(
                [
                    "ffmpeg", "-ss", str(processed_seconds), "-i", stream_url,
                    "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS),
                    "-f", "s16le", "pipe:1",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=10**8,
            )

        fallback_start_time = processed_seconds
        audio_buffer = b""

        while True:
            data = process.stdout.read(32000)
            if not data:
                break

            audio_buffer += data

            while len(audio_buffer) >= window_size:
                raw_audio = audio_buffer[:window_size]
                audio_buffer = audio_buffer[window_size:]

                current_window_start = fallback_start_time
                result = transcribe_audio(
                    raw_audio, current_window_start, WINDOW_SECONDS
                )
                print_result(result, current_window_start)

                found_time = find_target_in_result(result, current_window_start)
                if found_time is not None:
                    target_found = True
                    target_time = found_time
                    state.FOUND_DIALOGUE_TEXT = extract_matching_dialogue(result) or target_dialogue

                    print("\n" + "=" * 60)
                    print("TARGET DIALOGUE FOUND!")
                    print(f'Dialogue: "{TARGET_DIALOGUE}"')
                    print(f"Starts approximately at: {target_time:.2f}s")
                    print("=" * 60)

                    process.kill()
                    break

                processed_seconds += WINDOW_SECONDS
                fallback_start_time = processed_seconds

            if target_found:
                break

        process.wait()
        if target_found:
            break

        print("\n----------------------------------------")
        print(f"Stream stopped at {processed_seconds:.1f}s")
        print("----------------------------------------")

        if duration:
            remaining_video = duration - processed_seconds
            if 0 < remaining_video <= WINDOW_SECONDS and audio_buffer:
                actual_seconds = len(audio_buffer) / bytes_per_second
                print(f"\nProcessing final {actual_seconds:.2f}s...")
                result = transcribe_audio(
                    audio_buffer, processed_seconds, actual_seconds
                )
                print_result(result, processed_seconds)

                found_time = find_target_in_result(result, processed_seconds)
                if found_time is not None:
                    target_found = True
                    target_time = found_time
                    state.FOUND_DIALOGUE_TEXT = extract_matching_dialogue(result) or target_dialogue
                break

        reconnect_count += 1
        print("\nStream ended unexpectedly.")
        print("Getting a fresh stream URL...")
        print(f"Reconnect attempt {reconnect_count}/{MAX_RECONNECTS}")
        time.sleep(1)

    if not target_found:
        print("\nTarget dialogue was not found.")
        return None

    print("\n" + "=" * 60)
    print("RETRIEVING 5 SECONDS FROM DIALOGUE")
    print("=" * 60)
    print(f"Target starts at {target_time:.2f}s")
    print(
        f"Retrieval range: {target_time:.2f}s → "
        f"{target_time + RETRIEVE_SECONDS:.2f}s"
    )

    try:
        stream_url, duration = get_audio_stream(
            url, target_time, RETRIEVE_SECONDS
        )

        if stream_url.startswith("LOCAL_AUDIO:"):
            retrieve_input = stream_url.replace("LOCAL_AUDIO:", "", 1)
        else:
            retrieve_input = stream_url

        retrieve_process = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-ss", str(target_time), "-i", retrieve_input,
                "-t", str(RETRIEVE_SECONDS),
                "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS),
                "-f", "s16le", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**8,
        )

        retrieve_size = bytes_per_second * RETRIEVE_SECONDS
        retrieved_audio = b""

        while len(retrieved_audio) < retrieve_size:
            data = retrieve_process.stdout.read(32000)
            if not data:
                break
            retrieved_audio += data

        retrieve_process.wait()
        actual_seconds = len(retrieved_audio) / bytes_per_second

        if actual_seconds > 0:
            print(f"\nRetrieved {actual_seconds:.2f}s")
            result = transcribe_audio(
                retrieved_audio, target_time, actual_seconds
            )
            print("\n" + "=" * 60)
            print("5-SECOND RETRIEVAL")
            print("=" * 60)
            print_result(result, target_time)

    except Exception as e:
        print("\nCould not retrieve target audio:")
        print(type(e).__name__)
        print(e)

    print("\n" + "=" * 60)
    print("DONE")
    print(f"Target dialogue starts at approximately {target_time:.2f}s")
    print(f"Retrieved {RETRIEVE_SECONDS} seconds.")
    print("=" * 60)

    return target_time

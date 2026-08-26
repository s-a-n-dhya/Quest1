# Approach — Locating Dialogue in a Video

## Objective

Given a video URL and a dialogue line, automatically locate its first occurrence and return the timestamp, frame number, matched dialogue, and corresponding frame image.

## Pipeline

1. Resolve the media stream using `yt-dlp`.
2. For OK.ru, download audio sequentially in four chunks using FFmpeg and merge them into a local WAV cache.
3. Process the cached audio in 10-second windows and transcribe each window with Whisper `large-v3-turbo`.
4. Normalize the target and transcription, then perform substring matching to find the first occurrence.
5. Re-transcribe a focused 5-second segment around the detected timestamp for verification.
6. Resolve the video stream, obtain FPS with OpenCV, and calculate the frame number as `round(timestamp × FPS)`.
7. Extract one frame with FFmpeg and display the result through the Streamlit UI.

## Dialogue Matching

Text is lowercased, punctuation is removed, and whitespace is normalized before matching. Substring matching allows Whisper output to contain additional surrounding words.

## OK.ru Handling

OK.ru requires special handling because direct CDN downloads can fail. The application uses `yt-dlp` to resolve signed media URLs, while FFmpeg performs the actual transfer. Audio chunks are downloaded sequentially, with retries and fresh URL resolution for failed chunks, then cached locally.

## Output

The UI accepts only **Video URL** and **Dialogue**, and returns:

- Timestamp
- Frame Number
- Matched Dialogue
- Frame Image

## Key Design Choices

Windowed transcription avoids processing the entire video before a match is found. Whisper `large-v3-turbo` provides multilingual speech recognition with CPU fallback when CUDA is unavailable. The modular design separates configuration, OK.ru/media handling, search, Whisper inference, text matching, state, UI, and tests.

## Limitations

- Fast FFmpeg seeking may introduce a small frame-position error.
- ASR errors can cause a target line to be missed.
- CPU inference is slower than GPU inference.
- Fuzzy matching is not currently implemented.

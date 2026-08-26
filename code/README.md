# Modularized starter2

The original `starter2.py` has been split by responsibility:

- `config.py` — constants and user configuration
- `state.py` — runtime OK.ru cache state
- `whisper_engine.py` — Whisper model loading/transcription
- `text_utils.py` — text normalization and target matching
- `output.py` — transcript/result printing
- `okru.py` — OK.ru URL resolution and chunked audio download
- `media.py` — audio/video stream access and frame handling
- `search.py` — streaming, transcription search, and 5-second retrieval
- `main.py` — application entry point

## Run

Install Python dependencies from `requirements.txt` and make sure `ffmpeg` is available on PATH.

Then run:

```bash
python main.py
```

Edit `config.py` to change the video URL, target dialogue, chunk count, retry limits, or transcription window.

The refactor preserves the original sequential OK.ru chunking/cache approach rather than introducing concurrency.


## Unit tests

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run:

```bash
pytest -q
```


## Web UI

Install the UI dependency:

```bash
pip install -r requirements-ui.txt
```

Start the minimal interface:

```bash
streamlit run app.py
```

The UI accepts only:
- Video URL
- Dialogue

And returns:
- Timestamp
- Frame number
- Matched dialogue
- Corresponding frame image

`ffmpeg` must be installed and available on PATH.

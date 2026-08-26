# Find the Exact Frame Where a Dialogue Appears in a Media URL

## Dialogue Frame Finder

A minimal Streamlit app that takes a **video URL** and **dialogue**, then returns the matching **timestamp, frame number, dialogue, and frame image**.

### Requirements

* Windows
* Python 3.10/3.11
* FFmpeg on PATH
* Internet connection

### Setup

Open the project in VS Code and ensure the terminal is in the folder containing `app.py`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-ui.txt
```

Check FFmpeg:

```powershell
ffmpeg -version
```

### Run

```powershell
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

Enter the **Video URL** and **Dialogue**, then click **Find frame**.

### Output

* Timestamp
* Frame number
* Matched dialogue
* Frame image

### Pipeline

```text
URL → Audio → Whisper → Dialogue Match → Timestamp → FPS → Frame
```

### Tests

```powershell
pytest -q
```

Tests cover individual modules without running the full video/Whisper pipeline.

### Stop

Press:

```text
Ctrl + C
```

Restart with:

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

### OK.ru

**OK.ru is currently not supported reliably.** It may fail with connection-reset, SSL, or `403 Forbidden` errors. Further OK.ru-specific fixes are required.

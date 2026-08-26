# Unit tests

This folder contains pytest tests for the modularized application.

## Run all tests

From the project root:

```bash
pip install pytest
pytest -q
```

The tests mock network/download behavior where appropriate, so they do not intentionally download OK.ru media or run the Whisper model.

## Test coverage included

- Configuration sanity checks
- Text normalization and target matching
- Console result formatting
- yt-dlp retry behavior
- Non-OK.ru stream extraction
- Basic project-module import checks

The tests are designed as a starting point for expanding coverage around the media/search orchestration.

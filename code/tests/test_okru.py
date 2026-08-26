import okru


def test_extract_retries_success(monkeypatch):
    calls = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, download=False):
            calls.append(url)
            if len(calls) == 1:
                raise RuntimeError("temporary failure")
            return {"url": "https://example.test/media", "duration": 10}

    monkeypatch.setattr(okru.yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(okru.time, "sleep", lambda _: None)

    result = okru.yt_dlp_extract_with_retries(
        "https://ok.ru/video/test",
        "bestaudio/best",
        max_retries=2,
    )

    assert result["duration"] == 10
    assert len(calls) == 2


def test_extract_retries_failure(monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, download=False):
            raise RuntimeError("failure")

    monkeypatch.setattr(okru.yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(okru.time, "sleep", lambda _: None)

    try:
        okru.yt_dlp_extract_with_retries(
            "https://ok.ru/video/test",
            "bestaudio/best",
            max_retries=2,
        )
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        assert "after 2 attempts" in str(exc)

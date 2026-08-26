import media


def test_get_audio_stream_non_okru(monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, download=False):
            return {"url": "https://example.test/audio", "duration": 42}

    monkeypatch.setattr(media.yt_dlp, "YoutubeDL", FakeYDL)

    url, duration = media.get_audio_stream("https://example.test/video")
    assert url == "https://example.test/audio"
    assert duration == 42

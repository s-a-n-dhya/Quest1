import config


def test_config_has_required_values():
    assert config.VIDEO_URL
    assert config.MODEL_ID
    assert config.SAMPLE_RATE == 16000
    assert config.CHANNELS == 1
    assert config.BYTES_PER_SAMPLE == 2
    assert config.WINDOW_SECONDS > 0
    assert config.RETRIEVE_SECONDS > 0

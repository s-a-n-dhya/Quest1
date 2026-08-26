from text_utils import normalize_text, find_target_in_result


def test_normalize_text():
    assert normalize_text("Hello,   WORLD!") == "hello world"


def test_find_target_in_chunk():
    result = {
        "chunks": [
            {"text": "My mind rebels at stagnation.", "timestamp": (1.5, 3.0)}
        ],
        "text": "My mind rebels at stagnation.",
    }
    assert find_target_in_result(result, 10.0) == 11.5


def test_find_target_in_full_text_when_no_chunk_match():
    result = {
        "chunks": [],
        "text": "The speaker says my mind rebels at stagnation here.",
    }
    assert find_target_in_result(result, 20.0) == 20.0


def test_find_target_not_found():
    result = {"chunks": [{"text": "Something else", "timestamp": (0, 1)}], "text": "Something else"}
    assert find_target_in_result(result, 0.0) is None

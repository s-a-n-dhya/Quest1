"""Text normalization and target matching."""
import re

NORMALIZED_TARGET = ""


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def set_target_dialogue(dialogue):
    global NORMALIZED_TARGET
    NORMALIZED_TARGET = normalize_text(dialogue)


def find_target_in_result(result, window_start):
    for chunk in result.get("chunks", []):
        chunk_text = chunk.get("text", "").strip()
        if not chunk_text:
            continue

        if NORMALIZED_TARGET and NORMALIZED_TARGET in normalize_text(chunk_text):
            timestamp = chunk.get("timestamp")
            if timestamp:
                relative_start = timestamp[0]
                if relative_start is not None:
                    return window_start + relative_start

    full_text = result.get("text", "")
    if NORMALIZED_TARGET and NORMALIZED_TARGET in normalize_text(full_text):
        return window_start

    return None


def extract_matching_dialogue(result):
    """Return the first transcript chunk containing the target, if available."""
    for chunk in result.get("chunks", []):
        text = chunk.get("text", "").strip()
        if text and NORMALIZED_TARGET and NORMALIZED_TARGET in normalize_text(text):
            return text

    text = result.get("text", "").strip()
    if text and NORMALIZED_TARGET and NORMALIZED_TARGET in normalize_text(text):
        return text

    return None

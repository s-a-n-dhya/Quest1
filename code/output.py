"""Console output helpers."""
def print_result(result, start_time):
    text = result.get("text", "").strip()

    if text:
        print(f"\n[{start_time:.1f}s]")
        print(text)

    for chunk in result.get("chunks", []):
        chunk_text = chunk.get("text", "").strip()
        timestamp = chunk.get("timestamp")

        if not chunk_text or not timestamp:
            continue

        start, end = timestamp
        if start is not None:
            start += start_time
        if end is not None:
            end += start_time

        if start is not None and end is not None:
            print(f"   {start:.2f}s → {end:.2f}s : {chunk_text}")

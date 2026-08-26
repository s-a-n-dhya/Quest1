from output import print_result


def test_print_result(capsys):
    result = {
        "text": "Hello world",
        "chunks": [{"text": "Hello world", "timestamp": (0.0, 1.2)}],
    }

    print_result(result, 5.0)
    output = capsys.readouterr().out

    assert "Hello world" in output
    assert "5.00s" in output
    assert "6.20s" in output

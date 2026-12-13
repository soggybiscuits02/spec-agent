from spec_agent.models.streaming_json import JsonObjectStreamDetector


def test_detector_tracks_nested_objects_and_braces_inside_escaped_strings():
    detector = JsonObjectStreamDetector()
    chunks = [' {"x": "brace } and quote \\"', ' still string", "nested": {"v": 1']
    assert not detector.feed(chunks[0])
    assert not detector.feed(chunks[1])
    assert detector.feed('}}')
    assert detector.complete


def test_detector_requires_object_prefix_and_ignores_trailing_bytes_after_close():
    bad = JsonObjectStreamDetector()
    assert not bad.feed("[1]")
    assert bad.invalid_prefix

    detector = JsonObjectStreamDetector()
    assert detector.feed('{"ok":true}')
    assert detector.feed("not-json")

from flask_api.model_service import summarize
from flask_api.youtube import is_valid_video_id
from src.utils.text import preprocess_comment


def test_preprocess_lowercases_and_removes_symbols():
    assert preprocess_comment("GREAT Video!!! 🔥🔥") == "great video!!!"


def test_preprocess_keeps_negations():
    cleaned = preprocess_comment("This is not good")
    assert "not" in cleaned.split()
    assert "this" not in cleaned.split()


def test_preprocess_lemmatizes():
    assert preprocess_comment("cats dogs") == "cat dog"


def test_preprocess_handles_bad_input():
    assert preprocess_comment(None) == ""
    assert preprocess_comment("") == ""
    assert preprocess_comment("line one\nline two") == "line one line two"


def test_summarize_score():
    assert summarize([1, 1, -1, 0]) == {
        "total": 4,
        "counts": {"1": 2, "0": 1, "-1": 1},
        "score": 0.25,
    }
    assert summarize([])["score"] == 0.0


def test_video_id_validation():
    assert is_valid_video_id("dQw4w9WgXcQ")
    assert not is_valid_video_id("dQw4w9WgXc")
    assert not is_valid_video_id("dQw4w9WgXc&")

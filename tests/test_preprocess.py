"""Unit tests for text cleaning."""
from src.data.preprocess import clean_text


def test_removes_urls():
    s = "See https://example.com/foo and www.bar.com today."
    out = clean_text(s, lowercase=True, remove_urls=True, remove_html=False, remove_punct=False)
    assert "http" not in out and "www." not in out


def test_removes_html():
    s = "<p>Hello <b>world</b></p>"
    out = clean_text(s, lowercase=False, remove_urls=False, remove_html=True, remove_punct=False)
    assert "<" not in out and ">" not in out


def test_lowercase_and_punct():
    s = "Breaking: NEWS! Today."
    out = clean_text(s, lowercase=True, remove_urls=False, remove_html=False, remove_punct=True)
    assert out == "breaking news today"


def test_handles_non_string():
    assert clean_text(None, lowercase=True, remove_urls=True, remove_html=True, remove_punct=True) == ""

# -*- coding: utf-8 -*-
"""kogpt/api_keys.py: .env 읽기와 키 개수 자동 인식."""
from kogpt.api_keys import collect_keys, parse_env, resolve_keys


def test_parse_env_formats():
    text = '''
# 주석
NVIDIA_API_KEY=nvapi-aaa
export NVIDIA_API_KEY_2="nvapi-bbb"
NVIDIA_API_KEY_3='nvapi-ccc'   
NVIDIA_API_KEY_4=nvapi-ddd  # 뒤 주석
이상한 줄
'''
    env = parse_env(text)
    assert env["NVIDIA_API_KEY"] == "nvapi-aaa"
    assert env["NVIDIA_API_KEY_2"] == "nvapi-bbb"
    assert env["NVIDIA_API_KEY_3"] == "nvapi-ccc"
    assert env["NVIDIA_API_KEY_4"] == "nvapi-ddd"


def test_collect_any_count_and_order():
    env = {"NVIDIA_API_KEY_10": "k10", "NVIDIA_API_KEY": "k1", "NVIDIA_API_KEY_2": "k2", "OTHER": "x"}
    assert collect_keys(env=env) == ["k1", "k2", "k10"]
    assert collect_keys(env={"NVIDIA_API_KEY_3": "only"}) == ["only"]
    assert collect_keys(env={}) == []


def test_skip_placeholders_blank_dupes_and_list():
    env = {"NVIDIA_API_KEY": "nvapi-...", "NVIDIA_API_KEY_2": "", "NVIDIA_API_KEY_3": "real",
           "NVIDIA_API_KEYS": "real, extra ,"}
    assert collect_keys(env=env) == ["real", "extra"]


def test_resolve_from_env_file(tmp_path, monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith("NVIDIA_API_KEY"):
            monkeypatch.delenv(k)
    f = tmp_path / ".env"
    f.write_text("NVIDIA_API_KEY=a1\nNVIDIA_API_KEY_2=a2\nNVIDIA_API_KEY_3=a3\n", encoding="utf-8")
    assert resolve_keys(env_path=f) == ["a1", "a2", "a3"]
    monkeypatch.setenv("NVIDIA_API_KEY", "from-shell")          # 터미널 값이 .env보다 우선
    assert resolve_keys(env_path=f)[0] == "from-shell"


def test_resolve_key_files(tmp_path):
    a, b = tmp_path / "k1", tmp_path / "k2"
    a.write_text("x1\n"), b.write_text("x2")
    assert resolve_keys(key_files=f"{a},{b}") == ["x1", "x2"]

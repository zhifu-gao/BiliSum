"""The torchaudio wheel also ships a lib directory on non-Windows platforms."""

import importlib.metadata
import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("script", ["probe", "worker"])
@pytest.mark.parametrize("has_dll_api", [False, True])
def test_torchaudio_lib_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str, has_dll_api: bool
) -> None:
    lib = tmp_path / "torchaudio" / "lib"
    lib.mkdir(parents=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    register = Mock()
    if has_dll_api:
        monkeypatch.setattr(os, "add_dll_directory", register, raising=False)
    else:
        monkeypatch.delattr(os, "add_dll_directory", raising=False)

    if script == "probe":
        torch = SimpleNamespace(
            __file__=str(tmp_path / "torch" / "__init__.py"),
            __version__="2.0.0",
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)

        def version(name: str) -> str:
            if name == "yt-dlp":
                return "1.0"
            raise importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(importlib.metadata, "version", version)
        module = runpy.run_path(str(ROOT / "apps/service/src/video_sum_service/probe_script.py"))
        assert module["probe"]()["torchInstalled"] is True
    else:
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.delenv("VIDEO_SUM_DLL_PATHS", raising=False)
        model = Mock()
        model.generate.return_value = [{"text": "测试"}]
        funasr = SimpleNamespace(AutoModel=Mock(return_value=model))
        monkeypatch.setitem(sys.modules, "funasr", funasr)
        path = ROOT / "packages/core/src/video_sum_core/transcribe_funasr_subprocess.py"
        module = runpy.run_path(str(path))
        output = tmp_path / "output.json"
        module["transcribe_funasr"](
            audio_path=tmp_path / "test.wav",
            model_name="paraformer-zh",
            device="cpu",
            vad_model="",
            punc_model="",
            spk_model="",
            hub="ms",
            hotword="",
            progress_path=tmp_path / "progress.jsonl",
            output_path=output,
            duration=1.0,
        )
        assert json.loads(output.read_text(encoding="utf-8"))["segments"][0]["text"] == "测试"

    if has_dll_api:
        register.assert_called_once_with(str(lib))

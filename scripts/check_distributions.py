"""Install both builds outside the source tree and run their public speech interfaces."""

import subprocess
import sys
import tempfile
from pathlib import Path

SMOKE = """
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch
from langchain_core.documents.base import Blob
from langchain_gnani import AudioConfig, GnaniBatchSTT, GnaniSTT, GnaniTTS
from langchain_gnani.tools import GnaniTranscribeTool, GnaniTextToSpeechTool

package = files("langchain_gnani")
assert package.joinpath("py.typed").is_file()
assert Path(str(package)).resolve().is_relative_to(Path(sys.prefix).resolve())
assert version("langchain-gnani") == expected
with patch("gnani.stt.GnaniSTTClient.transcribe_bytes", return_value={"transcript":"hello"}), \\
     patch("gnani.tts.GnaniTTSClient.synthesize", return_value=b"audio"):
    text = GnaniSTT(api_key="test").invoke(Blob.from_data(b"clip", mime_type="audio/wav"))
    assert GnaniTTS(api_key="test").invoke(text) == b"audio"
"""


def main():
    import tomllib

    project = Path(__file__).resolve().parents[1]
    expected = tomllib.loads((project / "pyproject.toml").read_text())["project"][
        "version"
    ]
    if len(sys.argv) > 1 and sys.argv[1] != "v" + expected:
        raise SystemExit(f"Release tag must match package version v{expected}")
    dist = project / "dist"
    for pattern in ("*.whl", "*.tar.gz"):
        (artifact,) = dist.glob(pattern)
        with tempfile.TemporaryDirectory() as directory:
            env = Path(directory) / "env"
            subprocess.run(
                ["uv", "venv", "--python", sys.executable, str(env)],
                cwd=directory,
                check=True,
            )
            python = env / (
                "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
            )
            subprocess.run(
                ["uv", "pip", "install", "--python", str(python), str(artifact)],
                cwd=directory,
                check=True,
            )
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-c",
                    f"import sys\nexpected={expected!r}\n" + SMOKE,
                ],
                cwd=directory,
                check=True,
            )
            print(f"Installed and verified {artifact.name}", flush=True)


if __name__ == "__main__":
    main()

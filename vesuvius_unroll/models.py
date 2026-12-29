"""Install immutable Hugging Face model revisions, without credentials or a Hub cache."""

import os
import tempfile
from pathlib import Path

import requests

from .io import require, sha

WSM = "f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9"
EMA = "87584cb0c5aee205a051f784c213aa3e03e66691fc34f0609822911643fdeeba"
READER = "f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826"
HUB = "https://huggingface.co/"
ATLAS = "scrollprize/winding_surface_model_v3/resolve/c465422ef757649cbe3e4c9e0c98316129453e71/winding_surface_model_v3.pt"
INK = "domenicor046/reader-v5/resolve/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt"


def install(target, source, pin):
    target = Path(target)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            f = Path(tmp) / "checkpoint"
            try:
                with requests.get(
                    HUB + source, stream=True, timeout=(15, 120)
                ) as response:
                    response.raise_for_status()
                    with f.open("xb") as file:
                        for block in response.iter_content(chunk_size=2**20):
                            file.write(block)
            except requests.RequestException:
                raise RuntimeError(
                    f"Unable to download {source} from Hugging Face"
                ) from None
            require(sha(f) == pin, f"Checksum mismatch for {target.name}")
            os.link(f, target)
    require(sha(target) == pin, f"Refusing different checkpoint {target}")
    print("verified", target.name, pin)

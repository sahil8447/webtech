"""Fetch the model and demonstration image with integrity checks."""
import hashlib
from pathlib import Path
from subprocess import run
from tempfile import NamedTemporaryFile

ASSETS = Path(__file__).resolve().parent / "assets"
BASE = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/bb17b6c3eef36d80be441ae8e5339be66e8e3b7a/"
FILES = {
    "deploy.prototxt": (BASE + "deploy.prototxt",
                        "2d180f723b3109e21f8287f6b3c691390d07b60eed998327cd3259ffa0e50608"),
    "mobilenet_iter_73000.caffemodel": (BASE + "mobilenet_iter_73000.caffemodel",
                                       "52eed8be80522c152a17fb56740de705b79881bde1a167e0e747310523685fc7"),
    "dog.jpg": ("https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg",
                "5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866"),
}


def fetch():
    ASSETS.mkdir(exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = ASSETS / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with NamedTemporaryFile(dir=ASSETS, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            run(["curl", "-fsSL", "--retry", "2", "-o", str(temp), url], check=True)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    fetch()

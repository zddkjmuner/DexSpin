"""Fetch the Apache-2.0 Sharpa Wave right hand from MuJoCo Menagerie."""

import hashlib
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REVISION = "0b8773ab17a2472e819ac366cd9f73d4df352435"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/sharpa_wave"
ROOT = Path("thirdparty/sharpa_wave")
XML_SHA256 = "eeaf4820f6f860027f52ace012eac80ed38dd95d2547f17493b75749bfa3dc8a"
MESHES_SHA256 = "d9412fcff55fec4e29c2d2dcf116652ad26d5a53e212d84f906fab459491184f"


def mesh_paths(root):
    xml = (root / "right_hand.xml").read_bytes()
    if hashlib.sha256(xml).hexdigest() != XML_SHA256:
        raise ValueError("Unexpected Sharpa MJCF; check the pinned revision")
    return sorted("assets/right/" + mesh.attrib["file"] for mesh in ET.fromstring(xml).findall("asset/mesh"))


def verify(root):
    digest = hashlib.sha256()
    for path in mesh_paths(root):
        digest.update((root / path).read_bytes())
    if digest.hexdigest() != MESHES_SHA256 or not (root / "LICENSE").is_file():
        raise ValueError(f"Incomplete or modified Sharpa assets at {root}")


def main():
    if ROOT.exists():
        verify(ROOT)
        print(f"Verified {ROOT}")
        return
    ROOT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as folder:
        stage = Path(folder) / ROOT.name

        def download(path):
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"{URL}/{path}", timeout=60) as response:
                target.write_bytes(response.read())

        download("right_hand.xml")
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(download, ["LICENSE", *mesh_paths(stage)]))
        verify(stage)
        stage.rename(ROOT)
    print(f"Installed {ROOT}")


if __name__ == "__main__":
    main()

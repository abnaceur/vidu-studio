"""Read a private portrait's existing WebP pixels into two local playback caches."""

import argparse
import json
import os
import struct
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
from call import portraits
from call.voice import WORK
from PIL import Image


def prepare(folder):
    layout = json.loads((folder / "motion.json").read_text())["mouth"]
    width, height, cols = (layout[k] for k in ("width", "height", "cols"))
    links = layout["midpoints"]
    base = {index for index, neighbors in enumerate(links) if neighbors}
    frames = json.loads((folder / "opening.json").read_text())["frames"]
    if not base or not frames or any(type(i) is not int or i not in base for i in frames):
        raise ValueError("Expected a prepared introduction using the portrait's mouth poses.")
    first = base.copy()
    for left, right in pairwise(frames):
        middle = links[left].get(str(right))
        if middle is not None:
            first.add(middle)
    indices = set(range(len(links)))
    if not first < indices:
        raise ValueError("Invalid mouth pose layout.")
    with Image.open(folder / "atlas.webp") as atlas:
        if atlas.size != (width * cols, height * ((len(links) + cols - 1) // cols)):
            raise ValueError("The mouth pixels do not match motion.json.")
        pixels = np.asarray(atlas.convert("RGBA"))
    # Store complete tiles contiguously. The player can reference a pose
    # without allocating a full atlas canvas or reading back its pixels.
    tiles = pixels.reshape(-1, height, cols, width, 4).transpose(0, 2, 1, 3, 4)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for name, group in zip(portraits.POSE_FILES, (first, indices - first), strict=True):
            path = Path(temp) / name
            ids = sorted(group)
            with path.open("xb") as output:
                output.write(struct.pack("<III", width, height, len(ids)))
                output.write(np.asarray(ids, dtype="<u4").tobytes())
                for index in ids:
                    output.write(tiles[divmod(index, cols)].tobytes())
            path.chmod(0o600)
        for name in reversed(portraits.POSE_FILES):
            (Path(temp) / name).replace(folder / name)
    print(f"Prepared {len(first)} opening poses and {len(indices - first)} additional poses.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", help="Installed private portrait ID")
    studio = Path(os.environ.get("CALL_STUDIO_DIR", WORK / "studio")).expanduser()
    prepare(portraits.folder(studio / "portraits", parser.parse_args().agent))

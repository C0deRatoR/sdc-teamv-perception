"""Builds the P17 traffic-light crop dataset: data/lights/{train,val,test}/{red,yellow,green}/*.png

Sources:
  udacity   Udacity intro-to-self-driving-cars crops (their own train/test split)
  lisa      LISA Traffic Light Dataset, HF mirror dronefreak/LISA-Traffic-Lights (CC BY-NC-SA 4.0).
            Its train/val/test splits are whole video clips, so no clip appears in two splits.
  captured  Our own crops saved from the app with the `l` key (data/lights/captured/<colour>/)

    uv run python training/prepare_data.py
"""

import json
import random
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent / "data"
OUT = ROOT / "lights"
PUBLIC = ROOT / "public"
COLOURS = ("red", "yellow", "green")

UDACITY_REPO = "https://github.com/udacity/iSDC-P5-traffic-light-classifier-starter-code.git"
LISA_URL = "https://huggingface.co/datasets/dronefreak/LISA-Traffic-Lights/resolve/main/data/images"
LISA_SHARDS = {"train": range(6), "val": range(2), "test": range(8)}
LISA_COLOUR = {0: "green", 1: "green", 2: "green", 3: "red", 4: "red", 5: "yellow", 6: "yellow"}
LISA_TARGET_PER_COLOUR = {"train": 700, "val": 150, "test": 300}
LISA_MIN_BOX_HEIGHT_PX = 15  # smaller lights are a few blurry pixels
# metadata.jsonl boxes are [x, y, w, h] in a 640 x 640 resized space; the frames are 1280 x 960.
LISA_META_SIZE = 640
LISA_FRAME_SIZE = (1280, 960)
CROP_PADDING = 0.15  # match the slightly loose boxes YOLO draws around a light
CAPTURED_TEST_FRACTION = 0.2


DOWNLOAD_ATTEMPTS = 4


def download(url: str, path: Path) -> Path:
    """Skips files already on disk, so an interrupted run resumes. Retries network errors with backoff."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            urllib.request.urlretrieve(url, tmp)
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500 or attempt == DOWNLOAD_ATTEMPTS:
                raise RuntimeError(f"Download failed ({error.code}): {url}") from error
        except urllib.error.URLError as error:
            if attempt == DOWNLOAD_ATTEMPTS:
                raise RuntimeError(f"Download failed after {attempt} attempts: {url}") from error
        time.sleep(2**attempt)
    tmp.rename(path)
    return path


def save_crop(image, box: tuple[int, int, int, int], path: Path) -> bool:
    x, y, w, h = box
    pad_w, pad_h = round(w * CROP_PADDING), round(h * CROP_PADDING)
    crop = image[max(y - pad_h, 0) : y + h + pad_h, max(x - pad_w, 0) : x + w + pad_w]
    if crop.size == 0:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(path), crop)


def udacity() -> None:
    repo = PUBLIC / "udacity"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", UDACITY_REPO, str(repo)], check=True)
    for split, folder in (("train", "training"), ("test", "test")):
        for colour in COLOURS:
            for src in sorted((repo / "traffic_light_images" / folder / colour).glob("*")):
                dst = OUT / split / colour / f"udacity_{src.stem}.png"
                image = cv2.imread(str(src))
                if image is not None:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(dst), image)


def lisa() -> None:
    rng = random.Random(0)
    for split, shards in LISA_SHARDS.items():
        # (shard, file, box) per colour, in clip/frame order.
        boxes: dict[str, list[tuple[int, str, tuple[int, int, int, int]]]] = defaultdict(list)
        for shard in shards:
            meta = download(f"{LISA_URL}/{split}/shard_{shard:03d}/metadata.jsonl", PUBLIC / "lisa" / split / f"{shard}.jsonl")
            for line in meta.read_text().splitlines():
                record = json.loads(line)
                for box, category in zip(record["objects"]["bbox"], record["objects"]["categories"]):
                    sx, sy = LISA_FRAME_SIZE[0] / LISA_META_SIZE, LISA_FRAME_SIZE[1] / LISA_META_SIZE
                    x, y, w, h = round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy)
                    if h >= LISA_MIN_BOX_HEIGHT_PX:
                        boxes[LISA_COLOUR[category]].append((shard, record["file_name"], (x, y, w, h)))

        # Evenly spaced picks: neighbouring video frames are near-duplicates.
        chosen = []
        for colour, items in boxes.items():
            step = max(len(items) // LISA_TARGET_PER_COLOUR[split], 1)
            offset = rng.randrange(step)
            chosen += [(colour, *item) for item in items[offset::step][: LISA_TARGET_PER_COLOUR[split]]]

        frames = sorted({(shard, name) for _, shard, name, _ in chosen})
        print(f"lisa {split}: {len(chosen)} crops from {len(frames)} frames")

        def fetch(frame: tuple[int, str]) -> None:
            shard, name = frame
            download(f"{LISA_URL}/{split}/shard_{shard:03d}/{name}", PUBLIC / "lisa" / split / name)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, frames))

        for colour, shard, name, box in chosen:
            image = cv2.imread(str(PUBLIC / "lisa" / split / name))
            if image is not None:
                save_crop(image, box, OUT / split / colour / f"lisa_{Path(name).stem}_{box[0]}_{box[1]}.png")


def captured() -> None:
    """Our own crops. Each colour's frames are in capture order; the last 20 % of every
    capture session goes to test, so test frames are never neighbours of training frames."""
    for colour in COLOURS:
        sessions: dict[str, list[Path]] = defaultdict(list)
        for path in sorted((ROOT / "lights" / "captured" / colour).glob("*.png")):
            sessions[path.stem.rsplit("_", 1)[0]].append(path)
        for paths in sessions.values():
            cut = round(len(paths) * (1 - CAPTURED_TEST_FRACTION))
            for i, src in enumerate(paths):
                split = "train" if i < cut else "test"
                dst = OUT / split / colour / f"captured_{src.name}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)


def main() -> None:
    for split in ("train", "val", "test"):
        shutil.rmtree(OUT / split, ignore_errors=True)
    udacity()
    lisa()
    captured()
    for split in ("train", "val", "test"):
        counts = {c: len(list((OUT / split / c).glob("*.png"))) for c in COLOURS}
        print(f"{split:5} {counts}")


if __name__ == "__main__":
    main()

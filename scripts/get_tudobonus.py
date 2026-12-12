"""Download the TudoBonus sample images (CC BY 4.0) and store them resized to 448 px under data/raw/tudobonus/img."""

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "tudobonus"
URL = "https://huggingface.co/datasets/TudoBonus/tudobonus/resolve/main/{}"


def fetch(name: str) -> bool:
    out = DIR / "img" / (str(Path(name).with_suffix("")) + ".jpg")
    if out.exists():
        return True
    for _ in range(3):
        try:
            r = requests.get(URL.format(name), timeout=60)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            im.thumbnail((448, 448))
            out.parent.mkdir(parents=True, exist_ok=True)
            im.save(out, quality=90)
            return True
        except Exception:  # noqa: BLE001
            continue
    return False


def main() -> None:
    names = [n for n in (DIR / "files.txt").read_text().split("\n") if n]
    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(fetch, names))
    print(f"{sum(ok)}/{len(ok)} images")


if __name__ == "__main__":
    main()

"""Download the scans and calibration files used by the two-lidar experiment."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen


def fetch(data_dir: Path, destination: Path) -> None:
    schedule = json.loads((data_dir / "schedule.json").read_text())
    objects = set()
    for window in schedule:
        log, split = window["log"], window["split"]
        objects.add((split, f"{log}/sensors/lidar/{window['target']}.feather"))
        objects.add((split, f"{log}/calibration/egovehicle_SE3_sensor.feather"))
    first = schedule[0]
    objects.add(
        (first["split"], f"{first['log']}/sensors/lidar/{first['history']}.feather")
    )
    objects.add((first["split"], f"{first['log']}/city_SE3_egovehicle.feather"))

    def download(item):
        split, relative = item
        source = "https://argoverse.s3.amazonaws.com/datasets/av2/sensor/" + quote(
            f"{split}/{relative}"
        )
        path = (destination / relative).resolve()
        if destination.resolve() not in path.parents:
            raise ValueError("The schedule contains an invalid destination.")
        if path.is_file() and path.stat().st_size > 0:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with (
                urlopen(source, timeout=60) as response,
                temporary.open("wb") as stream,
            ):
                copyfileobj(response, stream)
                length = response.headers.get("Content-Length")
                if length and stream.tell() != int(length):
                    raise OSError(f"Incomplete transfer for {relative}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(download, sorted(objects)):
            pass
    print(f"{len(objects)} AV2 files available in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted planning_lidar data directory")
    parser.add_argument("destination", type=Path, help="Local AV2 data directory")
    args = parser.parse_args()
    fetch(args.data, args.destination)

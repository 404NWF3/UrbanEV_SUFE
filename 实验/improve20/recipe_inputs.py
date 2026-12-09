"""Download the pinned benchmark inputs needed to rerun recipe_profiles and recipe_selector."""
import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def download(entry, directory):
    path = directory / entry["file"]
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        with path.open("rb") as existing:
            if hashlib.file_digest(existing,"sha256").hexdigest()==entry["sha256"]:
                return
    tmp = path.with_suffix(path.suffix+".tmp")
    try:
        with urlopen(Request(entry["url"],headers={"User-Agent":"UrbanEV-reproduction"}),timeout=180) as source:
            with tmp.open("wb") as dest:
                shutil.copyfileobj(source,dest)
        with tmp.open("rb") as handle:
            if hashlib.file_digest(handle,"sha256").hexdigest()!=entry["sha256"]:
                raise ValueError(f"SHA256 mismatch for {entry['file']}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    records=json.loads((Path(__file__).parent/"recipe_inputs.json").read_text())["files"]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda entry:download(entry,args.directory),records))

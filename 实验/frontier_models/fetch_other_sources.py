"""Check the three bundled Apache-2.0 implementations against their pinned author commits."""
import argparse
from pathlib import Path
from urllib.request import urlopen


SOURCES = {
    "DLinear": (
        "cure-lab/LTSF-Linear", "0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6",
        ("models/DLinear.py", "LICENSE"),
    ),
    "TimeMixer": (
        "kwuking/TimeMixer", "e24610583b36fdd8c76cc17a8df4e65759a5f460",
        ("models/TimeMixer.py", "layers/Autoformer_EncDec.py", "layers/Embed.py",
         "layers/StandardNorm.py", "LICENSE"),
    ),
    "Informer": (
        "zhouhaoyi/Informer2020", "29f2a739226a509202a092b464163da81fa74960",
        ("models/model.py", "models/encoder.py", "models/decoder.py",
         "models/attn.py", "models/embed.py", "utils/masking.py", "LICENSE"),
    ),
}


def check_or_restore(restore):
    destination = Path(__file__).resolve().parent / "official"
    for model, (repository, commit, files) in SOURCES.items():
        for relative in files:
            url = f"https://raw.githubusercontent.com/{repository}/{commit}/{relative}"
            with urlopen(url, timeout=60) as response:
                content = response.read()
            if relative.endswith(".py"):
                # Flat package per author repo, avoiding collisions between upstream 'models' modules.
                original = content
                for prefix in (b"models.", b"layers.", b"utils."):
                    content = content.replace(b"from " + prefix, b"from .")
                if content != original:
                    content = b"# UrbanEV: converted upstream absolute imports to relative imports.\n" + content
            target = destination / model.lower() / Path(relative).name
            if restore:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            elif not target.exists() or target.read_bytes() != content:
                raise ValueError(f"Bundled file differs from the pinned source: {target}")
        print(f"{model} {commit} OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="Write the pinned source copies")
    check_or_restore(parser.parse_args().restore)

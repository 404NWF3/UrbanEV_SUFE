"""Check bundled sources against their immutable upstream revisions, or restore them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
SOURCES = {
    "official_patchtst": (
        "yuqinie98/PatchTST",
        "204c21efe0b39603ad6e2ca640ef5896646ab1a9",
        "PatchTST_supervised/",
        [
            "models/PatchTST.py",
            "layers/PatchTST_backbone.py",
            "layers/PatchTST_layers.py",
            "layers/RevIN.py",
        ],
    ),
    "official_itransformer": (
        "thuml/iTransformer",
        "c2426e68ca13f74aaec08045c5c724d8ad328124",
        "",
        [
            "model/iTransformer.py",
            "layers/Embed.py",
            "layers/SelfAttention_Family.py",
            "layers/Transformer_EncDec.py",
            "utils/masking.py",
        ],
    ),
}


def package_imports(path, original):
    """Make upstream absolute imports package-local. Delay two unused variant imports."""
    if path.suffix != ".py":
        return original
    text = original.decode("utf-8")
    imports = "from ." if path.parent.name == "layers" else "from ..layers."
    adapted = text.replace("from layers.", imports).replace("from utils.", "from ..utils.")
    if path.name == "SelfAttention_Family.py":
        adapted = adapted.replace("from reformer_pytorch import LSHSelfAttention\n", "")
        adapted = adapted.replace("from einops import rearrange\n", "")
        adapted = adapted.replace(
            "                    maskj_temp = rearrange(",
            "                    from einops import rearrange\n                    maskj_temp = rearrange(",
        )
        adapted = adapted.replace(
            "        self.attn = LSHSelfAttention(",
            "        from reformer_pytorch import LSHSelfAttention\n        self.attn = LSHSelfAttention(",
        )
    if adapted != text:
        adapted = "# UrbanEV: localized imports for offline use of the authors' model.\n" + adapted
    return adapted.encode("utf-8")


def objects():
    for folder, (repo, commit, prefix, files) in SOURCES.items():
        base = f"https://raw.githubusercontent.com/{repo}/{commit}/"
        yield ROOT / folder / "LICENSE", base + "LICENSE"
        for name in files:
            yield ROOT / folder / name, base + prefix + name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="Write the pinned source copies")
    restore = parser.parse_args().restore

    def check_or_restore(item):
        dest, url = item
        with urlopen(url, timeout=45) as response:
            expected = package_imports(dest, response.read())
        if restore:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(expected)
        elif dest.read_bytes() != expected:
            raise ValueError(f"Local source differs from pinned upstream: {dest}")
        return dest.relative_to(ROOT)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for name in pool.map(check_or_restore, objects()):
            print(name)


if __name__ == "__main__":
    main()

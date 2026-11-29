"""Download the pinned official dataset; verify upstream LFS hashes."""
import hashlib
from pathlib import Path
import urllib.request
REV = "7916cdf6ab75a462e77f20ab40428a10923998d5"
FILES = {
 "shopping_queries_dataset_examples.parquet": "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
 "shopping_queries_dataset_products.parquet": "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
 "shopping_queries_dataset_sources.csv": "a5fed8ecc016443de40bf3c63098f0e3f23bbe4daa4236f1c38b8c3184778c50"}
root = Path(__file__).resolve().parents[1] / "data/raw"
root.mkdir(parents=True, exist_ok=True)
for name, expected in FILES.items():
    path = root / name
    if not path.exists():
        host = "raw.githubusercontent.com" if name.endswith(".csv") else "media.githubusercontent.com/media"
        url = f"https://{host}/amazon-science/esci-data/{REV}/shopping_queries_dataset/{name}"
        temp = path.with_suffix(path.suffix + ".part")
        print("Downloading", name)
        urllib.request.urlretrieve(url, temp)
        if hashlib.file_digest(temp.open("rb"), "sha256").hexdigest() != expected:
            raise RuntimeError(f"Checksum failed: {name}")
        temp.replace(path)
    if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != expected:
        raise RuntimeError(f"Checksum failed: {name}")
    print("Verified", name)

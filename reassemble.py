from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
for receipt in root.rglob("*.mp4.sha256"):
    digest = receipt.read_text().split()[0]
    target = receipt.with_suffix("")
    payload = b"".join(chunk.read_bytes() for chunk in sorted((root / "parts" / digest).glob("[0-9][0-9][0-9]")))
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Missing or corrupt parts for {target}")
    if target.exists() and target.read_bytes() != payload:
        raise FileExistsError(target)
    target.write_bytes(payload)
    print(digest, target.relative_to(root))


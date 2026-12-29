"""Small and durable checkpoints for stage boundaries."""
from pathlib import Path
import tempfile, hashlib, json, os

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def encode(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'

def atomic(path, data):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as out:
        out.write(encode(data))
    os.replace(out.name,p)

def require(ok, message):
    if not ok:
        raise ValueError(message)

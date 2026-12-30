"""Download the two CC BY 4.0 archives and verify individual files against the registries."""
import hashlib
import json
import sys
import datetime as dt
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "indonesia": ("bsgrrzxsnp", 27312185, {
        "Indonesia Fintech dataset.csv": (143633561, "d6d2885a3b8615010955f780a8c9ad1db4dfc82b4f176b3cfc9ccbf9ee81f59b")}),
    "cooperative": ("fr99jcnkxg", 27381636, {
        "training set.csv": (100658413, "81699d42178d2aadebb50cd0f757b5c5114fb9cd1a845b95b2ca8f778053f7f8"),
        "test set.csv": (43121107, "74213d2462c2c1f0d654604d2e45a05cdb22ed654c912dbba7026505f4c9301f")})
}
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def digest(data):
    return hashlib.sha256(data).hexdigest()
def member(z, name):
    names = [k for k in z.namelist() if k.split('/')[-1] == name]
    if len(names) != 1:
        raise ValueError("Check the archive contents. Missing or duplicated member " + name)
    return names[0]
def check(z, key):
    valid = {}
    for name, (size, sha) in SOURCES[key][2].items():
        path = member(z, name)
        if z.getinfo(path).file_size != size:
            raise ValueError("Unexpected file size")
        with z.open(path) as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("File differs from the deposited release")
        valid[path] = [size, sha]
    return valid
def acquire(directory, key):
    target = Path(directory) / (key + ".zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    accession, size, _ = SOURCES[key]
    url = "https://data.mendeley.com/public-api/zip/" + accession + "/download/2"
    record = dict(start=utc(), url=url, doi="10.17632/" + accession + ".2")
    if not target.exists():
        req = urllib.request.Request(url, headers={"Accept-Encoding":"identity","User-Agent":"Credit archive research"})
        with urllib.request.urlopen(req, timeout=65) as src:
            record["http"] = src.status
            record["headers"] = {k:src.headers.get(k) for k in ("Date","Last-Modified","ETag","Content-Length")}
            data = src.read(size + 1)
        if len(data) != size:
            raise ValueError("Container changed. Use the verified deposited files and recheck the manifest.")
        with target.open("xb") as f:
            f.write(data)
    else:
        data = target.read_bytes()
        record["cache"] = True
    with zipfile.ZipFile(target) as z:
        record.update(end=utc(), sha=digest(data), bytes=len(data), members=check(z, key))
    if "cache" not in record:
        with target.with_suffix(".json").open("x", encoding="utf8") as out:
            json.dump(record, out, indent=2)
    print(json.dumps(record), flush=True)
if __name__ == "__main__":
    for key in sys.argv[2:] or SOURCES:
        acquire(sys.argv[1], key)

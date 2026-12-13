"""Copy the native LitSearch evidence from the authors' combined public ZIP."""
import argparse
import io
import zipfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

RELEASE = "https://drive.usercontent.google.com/download?id=13rtDaC3Buy47WVY8dXzYLP1ybRg8xD-N&export=download&confirm=t"


class RemoteZip(io.BufferedIOBase):
    """Supply zipfile's seeks using HTTP byte ranges."""

    def __init__(self):
        with urlopen(Request(RELEASE, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        target = (0, self.pos, self.size)[whence] + offset
        if target < 0:
            raise OSError("Negative seek position")
        self.pos = target
        return target

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.pos + size, self.size)
        if end <= self.pos:
            return b""
        headers = {"Range": f"bytes={self.pos}-{end-1}"}
        with urlopen(Request(RELEASE, headers=headers), timeout=120) as response:
            expected = f"bytes {self.pos}-{end-1}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"Release server did not return requested range {expected}")
            data = response.read()
        if len(data) != end - self.pos:
            raise OSError("Incomplete ZIP range")
        self.pos = end
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Local directory for the five input files")
    args = parser.parse_args()
    members = ["data/beir/custom_litsearch/qrels/test.tsv"]
    for strategy in ("hirank_llama8_20", "identifier_llama8_form3_50"):
        stem = f"{strategy}_42_0.1_None"
        members.extend([f"res/rerank/custom_litsearch/{stem}_contriever.json",
                        f"res/rerank/scores/custom_litsearch/{stem}_scores_contriever.json"])
    args.out.mkdir(parents=True, exist_ok=True)
    with RemoteZip() as source, zipfile.ZipFile(source) as bundle:
        for member in members:
            target = args.out / PurePosixPath(member).name
            target.write_bytes(bundle.read(member))  # zipfile verifies the member CRC.
            print(target)


if __name__ == "__main__":
    main()

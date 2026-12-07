import lmdb
from PIL import Image
import io


class LMDBReader:
    """
    LMDB reader for face image datasets stored as single-file LMDBs.

    Key formats:
      DISFA:    "{subject_id}/{frame_idx}.jpg"          e.g. "SN001/0.jpg"
      BP4D:     "{subject_id}/{task_id}/{frame_no}.jpg" e.g. "F001/T1/2440.jpg"
      BP4D+:    "{subject_id}/{task_id}/{frame_no}.jpg" e.g. "F001/T1/1204.jpg"

    Values: JPEG bytes, decoded to PIL RGB.
    """

    def __init__(self, lmdb_path: str):
        self.lmdb_path = lmdb_path
        self.env = lmdb.open(
            lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=32,
            subdir=False,
        )

    def read(self, key: str) -> "Image.Image | None":
        with self.env.begin(write=False) as txn:
            buf = txn.get(key.encode("utf-8"))
        if buf is None:
            return None
        return Image.open(io.BytesIO(buf)).convert("RGB")

    def read_batch(self, keys: list[str]) -> dict[str, "Image.Image | None"]:
        results = {}
        with self.env.begin(write=False) as txn:
            for key in keys:
                buf = txn.get(key.encode("utf-8"))
                results[key] = (
                    Image.open(io.BytesIO(buf)).convert("RGB") if buf else None
                )
        return results

    def key_exists(self, key: str) -> bool:
        with self.env.begin(write=False) as txn:
            return txn.get(key.encode("utf-8")) is not None

    def list_keys(self, prefix: str = "", limit: int = 100) -> list[str]:
        keys = []
        with self.env.begin(write=False) as txn:
            cursor = txn.cursor()
            for key, _ in cursor.iternext(keys=True, values=False):
                k = key.decode("utf-8")
                if k.startswith(prefix):
                    keys.append(k)
                    if len(keys) >= limit:
                        break
        return keys

    def __len__(self) -> int:
        return self.env.stat()["entries"]

    def close(self):
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

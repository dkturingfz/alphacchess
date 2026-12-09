"""Gzip JSONL shards shared by the data generators (distillation, self-play).

Each shard starts with a ``{"_header": {...}}`` line. Writers flush with a gzip sync flush
after every game so a killed process leaves readable shards; readers ignore a tail cut off
by an interruption (or by a power loss, which can leave a truncated gzip stream).
"""

from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path
from typing import Iterable


class ShardWriter:
    def __init__(self, out: Path, prefix: str, header: dict, shard_size: int, start_index: int):
        self.out, self.prefix, self.header, self.shard_size = out, prefix, header, shard_size
        self.index, self.count, self.fh, self.files = start_index, 0, None, []

    def write(self, rec: dict) -> None:
        if self.fh is None or self.count >= self.shard_size:
            self.close()
            name = f"{self.prefix}-{self.index:05d}.jsonl.gz"
            self.fh = gzip.open(self.out / name, "wt", encoding="utf-8")
            self.fh.write(json.dumps({"_header": self.header}) + "\n")
            self.files.append(name)
            self.index += 1
            self.count = 0
        self.fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.count += 1

    def flush(self) -> None:
        """Make everything written so far readable even if the process dies (gzip sync flush)."""
        if self.fh is not None:
            self.fh.flush()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def read_jsonl_gz(path: Path) -> Iterable[dict]:
    """Records of a shard; a tail cut off by an interrupted run is ignored."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    return
                if "_header" not in rec:
                    yield rec
    except (EOFError, OSError, zlib.error):
        return

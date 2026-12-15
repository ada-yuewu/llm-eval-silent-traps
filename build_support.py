"""Reproducible source archives without local file owners or wall-clock times."""

import gzip
import os
import tarfile
from pathlib import Path

from setuptools.command.sdist import sdist


class SourceArchive(sdist):
    """Keep setuptools' release tree and standardize its tar and gzip headers."""

    def make_archive(self, base_name, format, root_dir=None, base_dir=None, **kwargs):
        if format != "gztar" or root_dir or not base_dir:
            return super().make_archive(base_name, format, root_dir, base_dir, **kwargs)
        epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))

        def normalize(entry):
            entry.uid = entry.gid = 0
            entry.uname = entry.gname = ""
            entry.mtime = epoch
            entry.mode = 0o755 if entry.isdir() else 0o644
            return entry

        archive = Path(str(base_name) + ".tar.gz")
        archive.parent.mkdir(parents=True, exist_ok=True)
        with (
            archive.open("wb") as f,
            gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=epoch) as gz,
            tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as tar,
        ):
            tar.add(base_dir, filter=normalize)
        return str(archive)

# -*- coding: utf-8 -*-
"""本机 Python 3.8 运行课程脚本的兼容包装器（不修改课程代码）。

用法：python dev/run_with_compat.py self_check.py --submission 24050932吕展颜
"""
import hashlib
import runpy
import sys
from pathlib import Path

# hashlib.file_digest 是 Python 3.11+ API。
if not hasattr(hashlib, 'file_digest'):
    class _DigestResult:
        def __init__(self, value):
            self._value = value

        def hexdigest(self):
            return self._value

    def _file_digest(fileobj, algorithm):
        digest = hashlib.new(algorithm)
        for chunk in iter(lambda: fileobj.read(1024 * 1024), b''):
            digest.update(chunk)
        return _DigestResult(digest.hexdigest())

    hashlib.file_digest = _file_digest

# Path.is_relative_to 是 Python 3.9+ API。
if not hasattr(Path, 'is_relative_to'):
    def _is_relative_to(self, other):
        try:
            self.absolute().relative_to(Path(other).absolute())
            return True
        except ValueError:
            return False

    Path.is_relative_to = _is_relative_to

# tarfile.extractall(filter=...) 是 Python 3.12 API；3.8 下忽略该参数。
import tarfile

if 'filter' not in tarfile.TarFile.extractall.__doc__ if tarfile.TarFile.extractall.__doc__ else True:
    _orig_extractall = tarfile.TarFile.extractall

    def _extractall(self, *args, **kwargs):
        kwargs.pop('filter', None)
        return _orig_extractall(self, *args, **kwargs)

    tarfile.TarFile.extractall = _extractall

root = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, root)
script = Path(sys.argv[1]).resolve()
sys.argv = [str(script)] + sys.argv[2:]
runpy.run_path(str(script), run_name='__main__')

#!/usr/bin/env python3
"""Print the path of the ONNX Runtime shared library shipped with the onnxruntime Python
package (CPU build), for use as ORT_DYLIB_PATH in tests. Exit code 1 if not found."""

import glob
import os
import sys

try:
    import onnxruntime
except ImportError:
    sys.exit("onnxruntime is not installed (pip install onnxruntime)")

capi = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
patterns = ["libonnxruntime.so*", "libonnxruntime*.dylib", "onnxruntime.dll"]
hits = sorted(p for pat in patterns for p in glob.glob(os.path.join(capi, pat)))
if not hits:
    sys.exit(f"no ONNX Runtime library found in {capi}")
print(hits[0])

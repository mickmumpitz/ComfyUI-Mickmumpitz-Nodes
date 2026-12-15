"""Mickmumpitz change (Comfy Cloud): give Triton a C compiler when the machine has none.

Triton (used by ComfyUI-ReCaVSR's attention kernels) compiles a small launcher on first use and needs a C
compiler. Comfy Cloud's image has no gcc/clang. If the pip package ``ziglang`` is installed, this points
Triton's ``CC`` at ``zig cc`` through a tiny wrapper script. It does nothing on Windows, when ``CC`` is already
set, when gcc or clang exists, or when ziglang is missing, so normal PCs are unaffected.
"""

import importlib.util
import logging
import os
import shutil
import stat
import sys
import tempfile

LOG = logging.getLogger("MickmumpitzCloudCC")


def setup():
    if os.name != "posix" or os.environ.get("CC"):
        return None
    if shutil.which("gcc") or shutil.which("clang"):
        return None
    if importlib.util.find_spec("ziglang") is None:
        return None
    folder = os.path.join(tempfile.gettempdir(), "mm_zigcc")
    os.makedirs(folder, exist_ok=True)
    wrapper = os.path.join(folder, "cc")
    script = (
        "#!/bin/sh\n"
        f'export ZIG_GLOBAL_CACHE_DIR="${{ZIG_GLOBAL_CACHE_DIR:-{folder}/cache}}"\n'
        f'export ZIG_LOCAL_CACHE_DIR="${{ZIG_LOCAL_CACHE_DIR:-{folder}/cache}}"\n'
        f'exec "{sys.executable}" -m ziglang cc "$@"\n'
    )
    with open(wrapper, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(script)
    os.chmod(wrapper, os.stat(wrapper).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    os.environ["CC"] = wrapper
    LOG.warning("no C compiler found; Triton will use zig cc via %s", wrapper)
    return wrapper

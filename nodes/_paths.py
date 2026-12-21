"""Keeps typed-in file paths inside folders the user has opted into.

Path widgets can be set by anyone who can reach the ComfyUI API, so nodes that
read or write a typed-in path resolve it here first. Allowed are the ComfyUI
input, output and temp folders, plus every folder listed (one per line) in
``allowed_paths.txt`` in the root of this pack.
"""

import os

import folder_paths

ALLOWLIST_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "allowed_paths.txt")


def _extra_roots():
    if not os.path.isfile(ALLOWLIST_FILE):
        return []
    with open(ALLOWLIST_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    return [line for line in lines if line and not line.startswith("#")]


def _resolve(path, base, roots, action):
    full = os.path.realpath(os.path.join(base, str(path).strip()))
    for root in roots + _extra_roots():
        root = os.path.realpath(root)
        try:
            if os.path.commonpath([os.path.normcase(full), os.path.normcase(root)]) == os.path.normcase(root):
                return full
        except ValueError:  # different drives
            continue
    raise ValueError(
        f"'{path}' is outside the folders this node may {action}. Use the ComfyUI input or output folder, "
        f"or add your folder as a line to {ALLOWLIST_FILE}"
    )


def readable_path(path):
    """Absolute path for reading; a relative path is taken from the ComfyUI input folder."""
    base = folder_paths.get_input_directory()
    return _resolve(path, base, [base, folder_paths.get_output_directory(), folder_paths.get_temp_directory()], "read")


def writable_path(path):
    """Absolute path for writing; a relative path is taken from the ComfyUI output folder."""
    base = folder_paths.get_output_directory()
    return _resolve(path, base, [base, folder_paths.get_temp_directory()], "write to")

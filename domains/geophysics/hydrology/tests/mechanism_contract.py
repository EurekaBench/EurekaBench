"""Validate the submitted interface without importing submitted Python."""
import ast
import os
import re
import stat
from pathlib import Path

import numpy as np

INPUT_NAMES = ("catchment", "date", "prcp", "tmean", "pet", "streamflow")
ALLOWED_IMPORTS = frozenset(("numpy", "scipy", "torch", "hbv"))
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_SUBMISSION_BYTES = 1024 ** 3
FORBIDDEN_CALLS = frozenset(("open", "exec", "eval", "compile", "__import__", "getattr",
                           "setattr", "delattr", "globals", "locals", "vars", "breakpoint", "__builtins__"))
FORBIDDEN_ATTRIBUTES = frozenset(("ctypes", "ctypeslib", "f2py", "load", "save", "savez",
                                "savez_compressed", "loadtxt", "savetxt", "fromfile", "tofile",
                                "memmap", "DataSource", "load_library", "os", "sys", "subprocess", "builtins",
                                "environ", "system", "popen", "read_text", "write_text", "read_bytes", "write_bytes"))


class ContractFailure(ValueError):
    pass


def read_source(path):
    """Read one pinned regular file; reject links before any submitted code runs."""
    path = Path(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_SOURCE_BYTES:
                raise ContractFailure("mechanism.py must be a single-link regular file within 8 MiB")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(MAX_SOURCE_BYTES + 1)
            if len(raw) > MAX_SOURCE_BYTES:
                raise ContractFailure("mechanism.py exceeds 8 MiB")
            return raw.decode("utf-8")
        finally:
            os.close(fd)
    finally:
        os.close(directory)


def validate_source(source):
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ContractFailure(f"mechanism.py does not parse: {exc}") from exc
    recover = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "recover"]
    if len(recover) != 1:
        raise ContractFailure("define exactly one recover(data) function")
    args = recover[0].args
    if (len(args.posonlyargs) + len(args.args) != 1 or args.vararg or args.kwarg
            or args.kwonlyargs or args.defaults):
        raise ContractFailure("recover takes exactly one positional data argument")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_") and node.name != "recover":
            raise ContractFailure("recover must be the only public callable; prefix helpers with an underscore")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = ([x.name for x in node.names] if isinstance(node, ast.Import)
                       else [node.module or ""])
            if getattr(node, "level", 0) or any(x.split(".")[0] not in ALLOWED_IMPORTS or any(part.startswith("_") for part in x.split(".")) for x in modules):
                raise ContractFailure("only numpy, scipy, torch and hbv may be imported")
            if isinstance(node, ast.ImportFrom) and any(
                    x.name == "*" or x.name.startswith("_") or x.name in FORBIDDEN_ATTRIBUTES
                    or x.name in ("os", "sys", "subprocess", "ctypes") for x in node.names):
                raise ContractFailure("wildcard, private and nonnumeric imports are not permitted")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CALLS:
            raise ContractFailure(f"dynamic execution, reflection and file I/O are forbidden: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRIBUTES:
                raise ContractFailure(f"forbidden attribute: {node.attr}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.fullmatch(r"\d{8}", node.value):
                raise ContractFailure("memorized catchment identifiers are forbidden")
    return True


def validate_data(data):
    if not isinstance(data, dict) or set(data) != set(INPUT_NAMES):
        raise ContractFailure("recover receives exactly the six documented inputs")
    arrays = {k: np.array(v, copy=True) for k, v in data.items()}
    if arrays["catchment"].ndim != 1 or arrays["date"].ndim != 2:
        raise ContractFailure("invalid catchment/date shapes")
    n, days = arrays["date"].shape
    if n < 1 or days < 1 or arrays["catchment"].shape != (n,):
        raise ContractFailure("inconsistent input shapes")
    for key in ("prcp", "tmean", "pet", "streamflow"):
        value = arrays[key]
        if value.shape != (n, days) or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise ContractFailure(f"{key} must contain finite numeric daily records")
    if arrays["catchment"].dtype.kind not in "US" or arrays["date"].dtype.kind not in "US":
        raise ContractFailure("catchment/date must be strings, never pickle objects")
    return arrays


def validate_result(value, n, ranges):
    result = np.asarray(value)
    if result.shape != (n, 15) or result.dtype.kind not in "fiu" or not np.isfinite(result).all():
        raise ContractFailure(f"recover must return finite numeric parameters with shape ({n}, 15)")
    result = np.asarray(result, dtype=np.float64)
    low = np.array([r[0] for r in ranges.values()])
    high = np.array([r[1] for r in ranges.values()])
    if ((result < low) | (result > high)).any():
        raise ContractFailure("recovered parameters lie outside the documented HBV ranges")
    return result

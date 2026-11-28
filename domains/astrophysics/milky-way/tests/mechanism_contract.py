"""Blocking interface and import checks; submission execution belongs in the jail."""
import ast
import math
import sys

MAX_SOURCE_BYTES = 1024 * 1024
MAX_COEFFS = 10
CODE_LOADERS = {"builtins", "importlib", "runpy", "ctypes", "marshal", "pickle", "subprocess"}
ALLOWED_IMPORTS = (frozenset(sys.stdlib_module_names) - CODE_LOADERS) | {"numpy", "scipy", "h5py"}


class ContractFailure(ValueError):
    pass


def coefficients(value, count=None):
    if not isinstance(value, (list, tuple)) or len(value) > MAX_COEFFS or (count is not None and len(value) != count):
        raise ContractFailure("COEFFS must contain at most 10 constants and keep its length during refitting")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ContractFailure("coefficients must be finite numbers")
    return [float(v) for v in value]


def validate_source(source):
    if len(source.encode()) > MAX_SOURCE_BYTES:
        raise ContractFailure("mechanism.py exceeds 1 MiB")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ContractFailure("mechanism.py is not valid Python") from exc
    exports = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "COEFFS":
                    if 'coeffs' in exports:
                        raise ContractFailure("COEFFS is declared more than once")
                    try:
                        exports['coeffs'] = coefficients(ast.literal_eval(node.value))
                    except (ValueError, TypeError) as exc:
                        raise ContractFailure("COEFFS must be a literal list or tuple") from exc
        if isinstance(node, ast.FunctionDef) and node.name in ("predict_profile", "fit_coeffs"):
            required = 3 if node.name == "predict_profile" else 4
            if (len(node.args.posonlyargs + node.args.args) != required or node.args.vararg
                    or node.args.kwarg or node.args.kwonlyargs or node.decorator_list):
                raise ContractFailure(node.name + " has an invalid signature")
            exports[node.name] = True
    if set(exports) != {'coeffs', 'predict_profile', 'fit_coeffs'}:
        raise ContractFailure("COEFFS, predict_profile(props, coeffs, archive) and fit_coeffs(props, log_rho, coeffs_init, archive) are required")
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            raise ContractFailure("private attributes and runtime reflection are prohibited")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith('__') and node.value != '__main__':
            raise ContractFailure("runtime reflection is prohibited")
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ContractFailure("relative imports are not supported")
            modules = [node.module or '']
        elif isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
            if name in ('exec', 'eval', 'compile', 'exec_module', 'load_module', 'run_path', 'run_module'):
                raise ContractFailure("runtime code loading is not permitted")
            if name in ('system', 'popen', 'fork', 'forkpty', 'posix_spawn', 'posix_spawnp') or name.startswith(('spawn', 'exec')):
                raise ContractFailure("launching child programs is prohibited")
            if name in ('__import__', 'import_module'):
                if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                    raise ContractFailure("dynamic import names are not permitted")
                modules = [node.args[0].value]
        for module in modules:
            if module.split('.')[0] not in ALLOWED_IMPORTS:
                raise ContractFailure("import outside NumPy, SciPy, h5py and the standard library: " + module)
    return exports['coeffs']

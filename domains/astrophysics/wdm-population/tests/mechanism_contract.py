
import ast
import math

MAX_SOURCE_BYTES = 1024 * 1024
MAX_AST_NODES = 40000
MAX_COEFFS = 10
MAX_STATISTICS = 8
REQUIRED_FUNCTIONS = {"compute_statistics": ("props",), "predict_inv_mwdm": ("stats", "coeffs"), "fit_coeffs": ("stats", "inv_mwdm", "coeffs_init")}

# Explicit numeric API surface: no numpy.lib, random, ctypeslib, f2py,
# scipy.io, private modules, file-backed arrays, loading or serialization.
MODULE_EXPORTS = {
    "numpy": set("""
        abs absolute add all allclose amax amin angle any append arange arccos
        arccosh arcsin arcsinh arctan arctan2 arctanh argmax argmin argsort
        argwhere around array array_equal asarray atleast_1d atleast_2d
        atleast_3d average block broadcast_arrays broadcast_to cbrt ceil clip
        column_stack concatenate conj conjugate convolve copy copysign cos cosh
        count_nonzero cross cumsum cumprod deg2rad degrees diag diagonal diff
        digitize divide dot einsum empty empty_like equal exp exp2 expand_dims
        expm1 eye fabs finfo fix flatnonzero flip fliplr flipud float16 float32
        float64 floor floor_divide fmax fmin fmod full full_like gcd gradient
        greater greater_equal heaviside histogram histogram2d hypot identity
        imag inf inner insert int16 int32 int64 int8 interp intersect1d isclose
        isfinite isinf isnan isneginf isposinf issubdtype isscalar less less_equal
        linspace log log10 log1p log2 logaddexp logaddexp2 logspace logical_and
        logical_not logical_or logical_xor matmul max maximum mean median meshgrid
        min minimum mod moveaxis multiply nan nan_to_num nanargmax nanargmin
        nanmax nanmean nanmedian nanmin nanpercentile nanstd nansum nanvar ndim
        negative newaxis nonzero not_equal number ones ones_like outer pad
        percentile pi polyfit polyval positive power prod ptp quantile rad2deg
        radians ravel real reciprocal remainder repeat reshape resize roll
        rollaxis roots rot90 round searchsorted select shape sign signbit sin
        sinc sinh size sort split sqrt square squeeze stack std subtract sum
        swapaxes take tan tanh tensordot tile trace transpose trapezoid trapz
        tri tril triu true_divide trunc union1d unique unwrap vander var vdot
        vstack where zeros zeros_like ndarray linalg fft
    """.split()),
    "numpy.linalg": set("""cholesky cond det eig eigh eigvals eigvalsh inv
        lstsq matrix_power matrix_rank multi_dot norm pinv qr slogdet solve
        svd tensorinv tensorsolve LinAlgError""".split()),
    "numpy.fft": set("fft ifft fft2 ifft2 fftn ifftn rfft irfft rfft2 irfft2 rfftn irfftn fftfreq rfftfreq fftshift ifftshift".split()),
    "scipy": set("optimize integrate interpolate linalg special constants signal".split()),
    "scipy.signal": set("""convolve correlate fftconvolve oaconvolve lfilter
        lfilter_zi lfiltic sosfilt sosfilt_zi filtfilt sosfiltfilt butter cheby1
        cheby2 bessel detrend find_peaks peak_prominences peak_widths hilbert
        savgol_filter savgol_coeffs resample resample_poly decimate welch
        periodogram spectrogram coherence correlate2d convolve2d""".split()),
    "scipy.optimize": set("""minimize minimize_scalar least_squares leastsq
        curve_fit root root_scalar bisect brentq brenth ridder toms748 newton
        linprog lsq_linear nnls fixed_point approx_fprime check_grad
        LinearConstraint NonlinearConstraint Bounds OptimizeResult""".split()),
    "scipy.integrate": set("""quad quad_vec dblquad tplquad nquad fixed_quad
        simpson trapezoid cumulative_trapezoid cumulative_simpson romb
        solve_ivp odeint""".split()),
    "scipy.interpolate": set("""interp1d interpn griddata RegularGridInterpolator
        CubicSpline PchipInterpolator Akima1DInterpolator BarycentricInterpolator
        KroghInterpolator make_interp_spline make_lsq_spline BSpline
        UnivariateSpline InterpolatedUnivariateSpline RectBivariateSpline
        LinearNDInterpolator NearestNDInterpolator RBFInterpolator""".split()),
    "scipy.linalg": set("""solve solve_banded solve_triangular solveh_banded
        inv det norm pinv pinvh lstsq eig eigh eigvals eigvalsh svd svdvals
        diagsvd lu lu_factor lu_solve qr cholesky cho_factor cho_solve
        toeplitz solve_toeplitz circulant hankel block_diag expm logm sqrtm
        fractional_matrix_power schur solve_continuous_lyapunov
        solve_discrete_lyapunov LinAlgError""".split()),
    "scipy.special": set("""erf erfc erfi erfcx erfinv erfcinv gamma gammaln
        gammasgn gammainc gammaincc gammaincinv gammainccinv beta betaln
        betainc betaincinv digamma polygamma factorial factorial2 binom comb
        expit logit log_expit logsumexp softmax xlogy xlog1py entr rel_entr
        j0 j1 jv y0 y1 yv i0 i1 iv k0 k1 kv spherical_jn spherical_yn
        eval_legendre eval_chebyt eval_chebyu eval_hermite eval_laguerre
        airy ellipk ellipe hyp1f1 hyp2f1 zeta wofz lambertw roots_legendre
        roots_laguerre roots_hermite ndtr ndtri log_ndtr expn expi exp1""".split()),
    "scipy.constants": set("""pi golden golden_ratio c speed_of_light mu_0
        epsilon_0 h Planck hbar G gravitational_constant g e elementary_charge
        R gas_constant alpha fine_structure N_A Avogadro k Boltzmann sigma
        Stefan_Boltzmann Wien Rydberg m_e electron_mass m_p proton_mass m_n
        neutron_mass atomic_mass proton_mass electron_volt eV degree minute
        hour day year Julian_year inch foot yard mile nautical_mile angstrom
        astronomical_unit parsec light_year liter litre atm atmosphere bar
        calorie physical_constants value unit precision""".split()),
}

# These public attributes are needed on numerical arrays and scipy results.
# Attribute spelling is allowed globally, but private and reflective paths
# are never allowed. Only known numeric modules can be imported.
VALUE_ATTRIBUTES = set("""T real imag shape size ndim dtype itemsize flat
    astype copy flatten ravel reshape transpose swapaxes squeeze take repeat
    sum prod mean std var min max argmin argmax any all clip round conjugate
    conj cumsum cumprod diagonal dot nonzero sort argsort searchsorted tolist
    item fill x fun jac grad hess hess_inv success status message nfev njev nit
    cost optimality active_mask y t sol t_events y_events nlu eigenvalues
    eigenvectors statistic pvalue lower upper lb ub""".split())
ALLOWED_ATTRIBUTES = VALUE_ATTRIBUTES | set().union(*MODULE_EXPORTS.values())
SAFE_BUILTIN_NAMES = set("""abs all any bool dict divmod enumerate filter float
    int isinstance len list map max min next pow range reversed round set
    slice sorted sum tuple zip print Exception ValueError TypeError RuntimeError
    ArithmeticError FloatingPointError OverflowError ZeroDivisionError
    IndexError KeyError StopIteration NotImplementedError""".split())
FORBIDDEN_NAMES = set("""open exec eval compile globals locals vars dir getattr
    setattr delattr hasattr object type super memoryview bytearray bytes
    input help breakpoint exit quit license copyright credits __import__
    builtins importlib sys os io pathlib subprocess socket pickle marshal
    protocol load_test_set read_test_set""".split())


class ContractError(ValueError):
    pass


def _reject(node, message):
    raise ContractError(f"line {getattr(node, 'lineno', '?')}: {message}")


def _name(name, node):
    if name.startswith("__") or name in FORBIDDEN_NAMES:
        _reject(node, f"forbidden name {name!r}")


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, RecursionError, MemoryError) as exc:
        raise ContractError("COEFFS must be literal lists or tuples") from exc


def _immutable_literal(value):
    return (isinstance(value, (str, int, float, complex, bool, type(None)))
            or (isinstance(value, tuple) and all(_immutable_literal(v) for v in value)))


def _check_arguments(args):
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        _name(arg.arg, arg)
        if arg.annotation:
            _reject(arg, "annotations are not allowed")
    for arg in (args.vararg, args.kwarg):
        if arg:
            _name(arg.arg, arg)
            if arg.annotation:
                _reject(arg, "annotations are not allowed")
    for default in (*args.defaults, *(x for x in args.kw_defaults if x is not None)):
        try:
            value = ast.literal_eval(default)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ContractError("function defaults must be literals, never executable expressions") from exc
        if not _immutable_literal(value):
            _reject(default, "mutable default arguments are not allowed")


def _check_function(node):
    _name(node.name, node)
    if node.decorator_list or node.returns or node.type_comment or getattr(node, "type_params", []):
        _reject(node, "decorators, annotations and type parameters are not allowed")
    _check_arguments(node.args)


TASK_FIXED_CONSTANTS = {'omega_b': 0.049, 'h': 0.6711, 'n_s': 0.9691}


def _check_ast_depth(tree):
    pending = [(tree, 0)]
    while pending:
        node, depth = pending.pop()
        if depth > 128:
            _reject(node, 'mechanism source exceeds the AST nesting limit')
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))


def _validate_source_impl(source):
    """Return declared inputs/coefficients without executing source code."""
    if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ContractError("mechanism.py exceeds the 1 MiB source limit")
    try:
        tree = ast.parse(source, filename="mechanism.py")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ContractError(f"invalid mechanism source: {exc}") from exc
    _check_ast_depth(tree)
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ContractError("mechanism.py exceeds the AST size limit")
    definitions, metadata = set(), {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                _reject(node, "only literal PROPERTIES/STATISTICS/COEFFS may be assigned at module scope")
            name = node.targets[0].id
            if name not in ("PROPERTIES", "STATISTICS", "COEFFS") or name in metadata:
                _reject(node, "only one literal interface assignment is allowed at module scope")
            metadata[name] = _literal(node.value)
        elif isinstance(node, ast.FunctionDef):
            if node.name in definitions or node.name in ("PROPERTIES", "STATISTICS", "COEFFS"):
                _reject(node, "duplicate or conflicting function name")
            if node.name not in REQUIRED_FUNCTIONS and not node.name.startswith("_"):
                _reject(node, "additional helper functions must have names starting with one underscore")
            definitions.add(node.name)
            _check_function(node)
            if node.name in REQUIRED_FUNCTIONS:
                expected = REQUIRED_FUNCTIONS[node.name]
                if (tuple(a.arg for a in node.args.args) != expected or node.args.posonlyargs
                        or node.args.kwonlyargs or node.args.vararg or node.args.kwarg or node.args.defaults):
                    _reject(node, f"expected signature {node.name}{expected}")
        else:
            _reject(node, "module scope permits only numeric imports, literal declarations and function definitions")
    missing = set(REQUIRED_FUNCTIONS) - definitions
    if missing or set(metadata) != {"PROPERTIES", "STATISTICS", "COEFFS"}:
        raise ContractError(f"missing required definitions: {sorted(missing | ({'COEFFS'} - set(metadata)))}")
    properties, statistics = metadata["PROPERTIES"], metadata["STATISTICS"]
    for label, values in (("PROPERTIES", properties), ("STATISTICS", statistics)):
        if (not isinstance(values, (list, tuple)) or any(not isinstance(x, str) or not x or x.startswith("__") for x in values)
                or len(set(values)) != len(values)):
            raise ContractError(f"{label} must contain unique nonempty strings")
    if any(not x.startswith("Subhalo") or not x.replace("_", "").isalnum() for x in properties):
        raise ContractError("PROPERTIES must name Subfind Subhalo fields")
    if len(statistics) > MAX_STATISTICS:
        raise ContractError("STATISTICS may contain at most 8 names")
    if not properties:raise ContractError("PROPERTIES must declare the observed population fields")
    if any('ID' in name or name in {'SubhaloGrNr','SubhaloParent','SubhaloOffset','SubhaloOffsetType'} for name in properties):
        raise ContractError("identifiers/offsets are not physical population properties")
    coeffs = metadata["COEFFS"]
    if (not isinstance(coeffs, (list, tuple)) or len(coeffs) > MAX_COEFFS
            or any(type(x) not in (int, float) for x in coeffs)):
        raise ContractError("COEFFS must be a literal list or tuple of at most 10 finite numbers")
    try:
        coeffs = [float(x) for x in coeffs]
    except (ValueError, OverflowError) as exc:
        raise ContractError("COEFFS must contain finite float64 numbers") from exc
    if not all(math.isfinite(x) for x in coeffs):
        raise ContractError("COEFFS must contain finite float64 numbers")
    for node in nodes:
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith,
                             ast.Await, ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal,
                             ast.With, ast.Delete, ast.AnnAssign, ast.NamedExpr)):
            _reject(node, f"{type(node).__name__} is not permitted")
        if isinstance(node, ast.FunctionDef):
            _check_function(node)
        if isinstance(node, ast.Lambda):
            _check_arguments(node.args)
        if isinstance(node, ast.Name):
            _name(node.id, node)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            base = node.value
            while isinstance(base, ast.Subscript):
                base = base.value
            if isinstance(base, ast.Name) and base.id in ("PROPERTIES", "STATISTICS", "COEFFS"):
                _reject(node, "literal interface declarations are immutable")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in ALLOWED_ATTRIBUTES:
                _reject(node, f"attribute {node.attr!r} is outside the numerical API")
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                _reject(node, "attribute mutation is not allowed")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in MODULE_EXPORTS:
                    _reject(node, f"import {alias.name!r} is outside the numerical API")
                _name(alias.asname or alias.name.split('.')[0], node)
                if (alias.asname or alias.name.split('.')[0]) in (definitions | {"PROPERTIES", "STATISTICS", "COEFFS"}):
                    _reject(node, "import aliases may not replace declared functions or metadata")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in MODULE_EXPORTS:
                _reject(node, f"import {node.module!r} is outside the numerical API")
            for alias in node.names:
                if alias.name not in MODULE_EXPORTS[node.module]:
                    _reject(node, f"imported name {alias.name!r} is outside the numerical API")
                _name(alias.asname or alias.name, node)
                if (alias.asname or alias.name) in (definitions | {"PROPERTIES", "STATISTICS", "COEFFS"}):
                    _reject(node, "import aliases may not replace declared functions or metadata")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bytes):
                _reject(node, "binary data literals are not permitted")
    return {"properties": list(properties), "statistics": list(statistics), "coeffs": coeffs}


def validate_source(source):
    try:
        return _validate_source_impl(source)
    except RecursionError as error:
        raise ContractError('mechanism source exceeds the bounded analysis depth') from error

"""Prepare environments and launch independent Harbor trials."""
import argparse
import csv
import datetime as dt
import hashlib
import getpass
import json
import re
import tempfile
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import fire

from eurekabench.proxy import PLACEHOLDER_KEY

PACKAGE = Path(__file__).resolve().parent
AGENTS = {"codex": "eurekabench.agents:Codex", "claude-code": "eurekabench.agents:ClaudeCode"}
BODY_IMAGE = "docker://openworm/openworm:0.9.8"
TRIBE_PACKAGES = ["tribev2 @ git+https://github.com/facebookresearch/tribev2.git@af58661791a351a448a489042a28f6c37e1c14b7",
                  "fire==0.7.1", "imageio-ffmpeg>=0.5"]
TRIBE_OVERRIDES = ["torch==2.9.1", "torchvision==0.24.1", "transformers<5", "huggingface_hub<1", "pandas<3"]
TRIBE_IMPORTS = "import fire, numpy, imageio_ffmpeg, tribev2"
ARCHIVE_PACKAGES = {"camels": ["h5py>=3.10", "numpy>=1.26.4", "fire==0.7.1", "scipy>=1.14"],
                    "dreams": ["h5py>=3.10", "requests>=2.32", "globus-sdk>=3.41", "fire==0.7.1", "scipy>=1.14"]}
ARCHIVE_IMPORTS = {"camels": "import h5py, numpy, fire; from scipy.spatial import cKDTree; from scipy.stats import mannwhitneyu", "dreams": "import h5py, requests, globus_sdk, fire; from scipy.spatial import cKDTree"}
ARCHIVE_PACKAGES["hydrology"] = ["torch==2.13.0+cu126", "numpy==2.5.2", "scipy==1.17.1", "fire==0.7.1", "PyYAML==6.0.3", "--extra-index-url", "https://download.pytorch.org/whl/cu126"]
ARCHIVE_IMPORTS["hydrology"] = "import torch, numpy, scipy, fire; assert torch.__version__=='2.13.0+cu126' and torch.version.cuda=='12.6', 'hydrology requires its pinned CUDA torch build'"

ARCHIVE_PACKAGES["aimnet2"] = ['torch==2.13.0+cu126', 'numpy==2.5.2', 'scipy==1.17.1', 'ase==3.26.0', 'rdkit==2025.3.6', 'numba==0.68.1', 'pysisyphus==1.0.0', 'matplotlib==3.10.8', 'Pillow==12.0.0', 'fire==0.7.1', 'PyYAML==6.0.3', '--extra-index-url', 'https://download.pytorch.org/whl/cu126']
ARCHIVE_IMPORTS["aimnet2"] = 'import torch,ase,rdkit,numba,pysisyphus,numpy,scipy,fire; from pysisyphus.tsoptimizers.RSIRFOptimizer import RSIRFOptimizer; from pysisyphus.irc.EulerPC import EulerPC; assert torch.__version__==\'2.13.0+cu126\' and torch.version.cuda==\'12.6\'; assert numpy.__version__==\'2.5.2\'; from importlib.metadata import version; assert all(version(name)==wanted for name,wanted in {\'torch\': \'2.13.0+cu126\', \'numpy\': \'2.5.2\', \'scipy\': \'1.17.1\', \'ase\': \'3.26.0\', \'rdkit\': \'2025.3.6\', \'numba\': \'0.68.1\', \'pysisyphus\': \'1.0.0\', \'matplotlib\': \'3.10.8\', \'Pillow\': \'12.0.0\', \'fire\': \'0.7.1\', \'PyYAML\': \'6.0.3\'}.items()), "reaction backend dependency version mismatch"'

TORAX_PACKAGES = ["torax==1.4.3", "fire==0.7.1", "h5py", "contourpy", "scipy", "xarray", "netCDF4",
                  "jax[cuda12]==0.11.2"]
TORAX_IMPORTS = "import torax, xarray, contourpy, h5py, fire"
C302_COMMIT = "6cd861f8ca4d3241ee9cf4627884caa930dab53c"
C302_VERSIONS = {"fire": "0.7.1", "numpy": "1.26.4", "pyNeuroML": "1.3.22",
                 "libNeuroML": "0.6.7", "PyLEMS": "0.6.9", "neuromllite": "0.6.1",
                 "cect": "0.3.1", "wormneuroatlas": "0.0.7.3"}
C302_PACKAGES = [f"c302 @ git+https://github.com/openworm/c302.git@{C302_COMMIT}",
                 *(f"{name}=={version}" for name, version in C302_VERSIONS.items())]
C302_IMPORTS = ("import c302, neuroml, pyneuroml, lems, cect, wormneuroatlas, numpy, fire; "
                "import json; from importlib.metadata import version, distribution; from pathlib import Path; "
                f"expected={C302_VERSIONS!r}; "
                "assert all(version(name)==wanted for name,wanted in expected.items()), 'c302 dependency version mismatch'; "
                "origin=json.loads(distribution('c302').read_text('direct_url.json') or '{}'); "
                f"assert origin.get('vcs_info', {{}}).get('commit_id')=={C302_COMMIT!r}, 'c302 source commit mismatch'; "
                "assert list((Path(pyneuroml.__file__).parent/'lib').glob('jNeuroML*.jar')), 'jNeuroML jar is missing'; "
                "assert c302.DEFAULT_DATA_READER=='cect.readers.SpreadsheetDataReader'")
OFT_VERSION = "v26.9"
OFT_URL = ("https://github.com/OpenFUSIONToolkit/OpenFUSIONToolkit/releases/download/"
           f"{OFT_VERSION}/OpenFUSIONToolkit_{OFT_VERSION}-Linux-GNU-x86_64.tar.gz")
JULIA_VERSION = "1.11.9"
JULIA_URL = f"https://julialang-s3.julialang.org/bin/linux/x64/1.11/julia-{JULIA_VERSION}-linux-x86_64.tar.gz"
GPEC_REPO = "https://github.com/OpenFUSIONToolkit/GPEC.git"
GPEC_COMMIT = "cb18e386e2f8ddf4447f3434270126772129b7d1"
GPEC_RESOLVE = ('using Pkg; isempty(Pkg.Registry.reachable_registries()) && Pkg.Registry.add("General"); '
                "Pkg.resolve()")
GPEC_INSTALL = "using Pkg; Pkg.instantiate(); Pkg.precompile()"
GPEC_CHECK = ("using GeneralizedPerturbedEquilibrium: LocalStability; "
              "isdefined(LocalStability, :ballooning_alpha_boundaries) || error(\"no ballooning boundaries\")")
LM_PACKAGES = ["torch==2.13.0", "torchvision==0.28.0", "vllm==0.27.1", "transformers==5.15.0", "peft==0.18.1",
               "datasets==4.5.0", "accelerate==1.13.0", "transformer-lens==2.17.0",
               "MIB_circuit_track @ git+https://github.com/hannamw/MIB-circuit-track"
               "@b759df34433c9e31043ba9e02908ce0bf20e894f",
               "scipy==1.17.1", "numpy==2.5.2", "fire==0.7.1", "PyYAML==6.0.3", "huggingface-hub==1.27.0",
               "safetensors==0.8.0", "tokenizers==0.22.2", "wandb==0.25.1", "einops==0.8.2", "jaxtyping==0.3.9",
               "pandas==2.3.3", "scikit-learn==1.8.0", "tqdm==4.67.3", "rich==14.2.0", "sentencepiece==0.2.1",
               "protobuf==6.33.6"]
LM_OVERRIDES = ["numpy==2.5.2", "huggingface-hub==1.27.0", "beartype==0.22.9", "transformers==5.15.0"]
LM_IMPORTS = ("import torch, vllm, transformers, peft, transformer_lens, eap.graph, MIB_circuit_track, datasets, "
              "scipy, fire, yaml, wandb, rich; assert torch.version.cuda, 'a CPU-only torch'")
LM_MODELS = ["Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B", "google/gemma-2-2b"]
LM_IMAGE_MODELS = ["meta-llama/Llama-3.1-8B"]
LM_TOKEN = "export HF_TOKEN first; the gated meta-llama/Llama-3.1-8B and google/gemma-2-2b are downloaded with it"
LM_FETCH = """import json, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    path = snapshot_download(repo, token=os.environ.get("HF_TOKEN") or None,
                             revision=json.loads(os.environ.get("EUREKA_LM_REVISIONS", "{}" )).get(repo),
                             allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.tiktoken", "tokenizer*"])
    if not any(Path(path).rglob("*.safetensors")):
        raise SystemExit(f"no weight shards downloaded for {repo}")
    print("ready:", repo, flush=True)
"""
DREAMS_LOGIN = """import importlib.util, sys, tempfile
spec = importlib.util.spec_from_file_location("simulator", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with tempfile.TemporaryDirectory(prefix="dreams_login_") as root:
    hosts = module.Simulator(root + "/observations", "/workspace/observations", root).extra_hosts()
print("the DREAMS archive answers from", hosts)
"""
SCORES_LINE = "=" * 78
VERIFIER_SUFFIX = "-verifier"


def required_agent(model):
    """Provider/API prefixes do not change the native model family."""
    leaf = str(model).rsplit("/", 1)[-1].strip().lower()
    if leaf.startswith("gpt-"):
        return "codex"
    if leaf.startswith("claude-"):
        return "claude-code"
    return None

def validate_model_routes(pairs):
    """Reject a known family/scaffold mismatch before any provider or GPU work."""
    for agent, model in pairs:
        required = required_agent(model)
        if required is not None and agent != required:
            raise ValueError(f"Model {model!r} requires agent={required!r}, got {agent!r}")

def codex_catalog_path():
    bundled = PACKAGE / "configs/codex_models.json"
    return bundled if bundled.is_file() else PACKAGE.parent / "configs/codex_models.json"


def domains_dir():
    inside = PACKAGE / "domains"
    return inside if inside.is_dir() else PACKAGE.parent / "domains"


def simulator_directory(task_dir, settings, *, client=False):
    source = settings.get("client_source", settings.get("source")) if client else settings.get("source")
    if source is None:
        return Path(task_dir) / "simulator"
    if not isinstance(source, str) or "\\" in source:
        raise ValueError("simulator source must be a relative domains path")
    parts = source.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("simulator source must stay within domains")
    root = domains_dir().resolve()
    directory = root
    for part in parts:
        directory = directory / part
        if directory.is_symlink():
            raise ValueError("simulator source must not contain symbolic links")
    directory = directory.resolve(strict=True)
    if not directory.is_relative_to(root):
        raise ValueError("simulator source escaped domains")
    for filename in (("bb_cli.py",) if client else ("simulator.py", "bb_cli.py")):
        path = directory / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("simulator source is missing a regular " + filename)
    return directory



def snapshot_simulator(task_dir, settings, destination):
    """Pin immutable task inputs to one private trial before its service starts."""
    task_dir, destination = Path(task_dir), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("simulator source destination already exists")
    temporary = Path(tempfile.mkdtemp(prefix=".simulator-source-", dir=destination.parent))
    try:
        own = task_dir / "simulator"
        source = simulator_directory(task_dir, settings)
        if own.is_dir() and source.resolve() != own.resolve() and any(own.glob("*.py")):
            raise ValueError("task must use one simulator source, without local implementation overlays")
        shutil.copytree(source, temporary / "simulator", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        client = simulator_directory(task_dir, settings, client=True) / "bb_cli.py"
        shutil.copyfile(client, temporary / "simulator/bb_cli.py")
        shutil.copytree(task_dir / "environment", temporary / "environment")
        helpers = task_dir / "tests/src"
        if helpers.is_dir():
            shutil.copytree(helpers, temporary / "tests/src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination

def scratch_path(scratch_dir):
    path = Path(scratch_dir) if scratch_dir else Path("/tmp") / getpass.getuser() / "eurekabench"
    configure_build_cache(path)
    return path


def configure_build_cache(scratch):
    """Keep preparation downloads with scratch, respecting explicit cache overrides."""
    for key, name in (("UV_CACHE_DIR", "uv"), ("PIP_CACHE_DIR", "pip"),
                      ("APPTAINER_CACHEDIR", "oci"), ("APPTAINER_TMPDIR", "build")):
        path = Path(os.environ.setdefault(key, str(Path(scratch) / "build_cache" / name)))
        path.mkdir(parents=True, exist_ok=True)


def codex_config(url):
    return {"model_provider": "eureka", "model_catalog_json": "/root/codex_models.json",
            "features": {"enable_request_compression": False},
            "model_providers": {"eureka": {"name": "Eureka host gateway", "base_url": url,
                "wire_api": "responses", "env_key": "OPENAI_API_KEY",
                "requires_openai_auth": False, "supports_websockets": False}}}


def native_agent_options(agent, url, effort, auth_mode, *, web_search=True):
    extra = {"CLAUDE_CODE_OAUTH_TOKEN": "", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}
    result = {"reasoning_effort": effort, "extra_env": extra}
    if agent == "codex":
        extra.update(OPENAI_BASE_URL=url, OPENAI_API_KEY=PLACEHOLDER_KEY)
        result.update(web_search="live" if web_search else "disabled", config=codex_config(url))
    elif agent == "claude-code":
        extra.update(ANTHROPIC_BASE_URL=url)
        if auth_mode == "subscription":
            extra["CLAUDE_CODE_OAUTH_TOKEN"] = "eureka-host-subscription-proxy"
        else:
            extra["ANTHROPIC_API_KEY"] = PLACEHOLDER_KEY
        result["config"] = {}
        if not web_search:
            result["disallowed_tools"] = "WebSearch,WebFetch"
    else:
        raise ValueError("Unsupported native agent")
    return result


def required_keys(agent, model):
    if model.startswith("litellm_proxy/"):
        return ["LLM_API_KEY", "LLM_BASE_URL"]
    if agent == "codex":
        return ["OPENAI_API_KEY"]
    return ["ANTHROPIC_API_KEY"]


def task_images(config):
    names = [config["environment"]["docker_image"], config["metadata"].get("verifier_image")]
    return [name for name in names if name]


def image_recipe(domain, image):
    definition = domains_dir() / domain / "image.def"
    source = definition.read_text()
    matches = []
    for path in sorted((domains_dir() / domain).rglob("task.toml")):
        config = tomllib.loads(path.read_text())
        if image in task_images(config):
            matches.append(config)
    if not matches:
        raise ValueError(f"No task in {domain} uses image {image}")
    field = "verifier_build_args" if image.endswith(VERIFIER_SUFFIX + ".sif") else "image_build_args"
    profiles = [json.dumps([config["metadata"].get("lm_models"), config["metadata"].get(field, {})],
                           sort_keys=True) for config in matches]
    if len(set(profiles)) != 1:
        raise ValueError(f"Tasks sharing image {image} disagree on its build inputs")
    starts = [match.start() for match in re.finditer(r"(?m)^Bootstrap:", source)]
    if not starts:
        raise ValueError(f"No image header in {definition}")
    blocks = [source[start:end] for start, end in zip(starts, starts[1:] + [len(source)])]
    if len(blocks) == 1:
        recipe = blocks[0]
    else:
        stages = {}
        for block in blocks:
            stage = re.search(r"(?m)^Stage:\s*([^\n]+)", block)
            if stage is None or stage[1].strip() in stages:
                raise ValueError(f"Missing or duplicate stage in {definition}")
            stages[stage[1].strip()] = block
        if Path(image).stem not in stages:
            raise ValueError(f"No stage for {image} in {definition}")
        recipe = stages[Path(image).stem]
    recipe = re.sub(r"(?m)^Stage:[^\n]*\n", "", recipe).rstrip() + "\n"
    return definition, recipe, matches[0], dict(matches[0]["metadata"].get(field, {}))


def render_image_recipe(recipe, values):
    defaults, output, section = {}, [], ""
    for line in recipe.splitlines(keepends=True):
        if line.startswith("%"):
            section = line.split()[0][1:]
        if section == "arguments":
            if line.startswith("%") or not line.strip() or line.lstrip().startswith("#"):
                continue
            key, separator, value = line.strip().partition("=")
            if not separator:
                raise ValueError("Invalid image build argument")
            defaults[key.strip()] = value.strip()
        else:
            output.append(line)
    supplied = {**defaults, **values}
    def substitute(match):
        name = match[1]
        if name not in supplied or not isinstance(supplied[name], str) or "\n" in supplied[name]:
            raise ValueError(f"Missing or invalid image build argument: {name}")
        return supplied[name]
    return re.sub(r"{{\s*(\w+)\s*}}", substitute, "".join(output)).rstrip() + "\n"


def build_image(domain, scratch, image):
    name = Path(image).stem
    definition, recipe, task_config, build_arguments = image_recipe(domain, image)
    (scratch / "sif").mkdir(parents=True, exist_ok=True)
    if domain == "computer-science":
        build_lm(scratch)
        models = task_config.get("metadata", {}).get("lm_models")
        if models:
            assets = prepare_lm_assets(scratch, models)
            stage = scratch / "hf_stage" / name
            if stage.exists():
                shutil.rmtree(stage)
            seed_lm_assets(assets, stage, models)
        else:
            stage = scratch / "hf_stage"
            fetch_models(scratch, LM_IMAGE_MODELS, dict(HF_HOME=str(stage), HF_HUB_DISABLE_SYMLINKS="1"))
        build_arguments["HF_STAGE"] = str(stage)
    if name.endswith(VERIFIER_SUFFIX):
        base = scratch / "sif" / f"{name.removesuffix(VERIFIER_SUFFIX)}.sif"
        if not base.is_file():
            sys.exit(f"the image {image} is built on {base}, which is missing")
        build_arguments["BASE"] = str(base)
    # Squashfs otherwise sizes threads/memory to the whole shared node.
    # Respect the build step's CPU allocation and bound compression memory.
    build_cpus = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
    compressor = os.environ.get("EUREKA_SIF_COMPRESSOR", "zstd")
    if compressor not in {"zstd", "gzip"}:
        raise ValueError("EUREKA_SIF_COMPRESSOR must be zstd or gzip")
    squashfs_args = f"-comp {compressor} -processors {build_cpus} -mem 2G"
    if compressor == "zstd":
        squashfs_args += " -Xcompression-level 3"
    build_binds = []
    recipe = render_image_recipe(recipe, build_arguments)
    for kind, variable, target in (("uv", "UV_CACHE_DIR", "/var/cache"), ("pip", "PIP_CACHE_DIR", "/var/tmp")):
        if f"export {variable}={target}" not in recipe:
            continue
        cache = Path(os.environ.get(variable) or scratch / "build-cache" / kind).resolve()
        cache.mkdir(parents=True, exist_ok=True)
        if any(c in str(cache) for c in (":", ",", "\n")):
            raise ValueError("unsupported build-cache path")
        build_binds += ["--bind", f"{cache}:{target}"]
    with tempfile.TemporaryDirectory(prefix=".building-", dir=scratch / "sif") as folder:
        candidate = Path(folder) / image
        effective = Path(folder) / "image.def"
        effective.write_text(recipe)
        subprocess.run(["apptainer", "build", "--force", "--mksquashfs-args",
                        squashfs_args, *build_binds,
                        str(candidate), str(effective)], check=True)
        os.replace(candidate, scratch / "sif" / image)


def c302_network_ready(scratch):
    python = scratch / "venvs" / "c302" / "bin" / "python"
    java = shutil.which("java")
    if not python.is_file() or not java:
        return False
    return (subprocess.run([java, "-version"], capture_output=True, timeout=30).returncode == 0
            and subprocess.run([str(python), "-c", C302_IMPORTS], capture_output=True,
                               timeout=120).returncode == 0)

def build_c302_network(scratch):
    """Prepare the pinned neural-network backend, without an OpenWorm body image."""
    java = shutil.which("java")
    if not java:
        raise RuntimeError("Java is required for the c302-network jNeuroML backend; load Java on this node before --prepare")
    subprocess.run([java, "-version"], capture_output=True, check=True, timeout=30)
    venv = scratch / "venvs" / "c302"
    python = venv / "bin" / "python"
    if not python.is_file():
        subprocess.run(["uv", "venv", str(venv), "--python", "3.12"], check=True)
    if not c302_network_ready(scratch):
        subprocess.run(["uv", "pip", "install", "--python", str(python), *C302_PACKAGES], check=True)
    subprocess.run([str(python), "-c", C302_IMPORTS], check=True, timeout=120)

def build_body(scratch):
    body = scratch / "openworm_sandbox"
    if (body / "home" / "ow").is_dir():
        return
    if body.exists():
        subprocess.run(["chmod", "-R", "u+rwX", str(body)], stderr=subprocess.DEVNULL)
        shutil.rmtree(body, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    subprocess.run(["apptainer", "build", "--sandbox", str(body), BODY_IMAGE], check=True)


def build_tribe(scratch):
    venv = scratch / "venvs" / "tribe"
    python = venv / "bin" / "python"
    if not python.is_file():
        subprocess.run(["uv", "venv", str(venv), "--python", "3.12"], check=True)
    if subprocess.run([str(python), "-c", TRIBE_IMPORTS], capture_output=True).returncode != 0:
        overrides = scratch / "venvs" / "tribe-overrides.txt"
        overrides.write_text("\n".join(TRIBE_OVERRIDES) + "\n")
        subprocess.run(["uv", "pip", "install", "--python", str(python), *TRIBE_PACKAGES,
                        "--override", str(overrides)], check=True)
    subprocess.run([str(python), "-c", TRIBE_IMPORTS], check=True)
    ffmpeg = subprocess.run([str(python), "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                            capture_output=True, text=True, check=True).stdout.strip()
    (scratch / "bin").mkdir(parents=True, exist_ok=True)
    link = scratch / "bin" / "ffmpeg"
    link.unlink(missing_ok=True)
    link.symlink_to(ffmpeg)


def build_archive(scratch, family):
    venv = scratch / "venvs" / family
    python = venv / "bin" / "python"
    if not python.is_file():
        subprocess.run(["uv", "venv", str(venv), "--python", "3.12"], check=True)
    if subprocess.run([str(python), "-c", ARCHIVE_IMPORTS[family]], capture_output=True).returncode != 0:
        subprocess.run(["uv", "pip", "install", "--python", str(python), *ARCHIVE_PACKAGES[family]], check=True)
    subprocess.run([str(python), "-c", ARCHIVE_IMPORTS[family]], check=True)


def build_torax(scratch):
    venv = scratch / "venvs" / "torax"
    python = venv / "bin" / "python"
    if not python.is_file():
        subprocess.run(["uv", "venv", str(venv), "--python", "3.12"], check=True)
    if subprocess.run([str(python), "-c", TORAX_IMPORTS], capture_output=True).returncode != 0:
        subprocess.run(["uv", "pip", "install", "--python", str(python), *TORAX_PACKAGES], check=True)
    subprocess.run([str(python), "-c", TORAX_IMPORTS], check=True)


def edge_paths(scratch):
    oft = scratch / "oft" / f"OpenFUSIONToolkit_{OFT_VERSION}-Linux-GNU-x86_64"
    return {"oft": oft, "mesh": oft / "examples" / "TokaMaker" / "DIIID" / "DIIID_mesh.h5",
            "meshes": scratch / "nt_edge_mesh", "julia": scratch / "julia" / f"julia-{JULIA_VERSION}",
            "gpec": scratch / "GPEC", "depot": scratch / "julia_depot",
            "ready": scratch / "GPEC" / ".eurekabench_ready"}


def edge_ready(scratch):
    paths = edge_paths(scratch)
    return paths["mesh"].is_file() and (paths["julia"] / "bin" / "julia").is_file() and paths["ready"].is_file()


def unpack(url, target):
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "download.tar.gz"
    subprocess.run(["curl", "-L", "--fail", "-o", str(archive), url], check=True)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(target)], check=True)
    archive.unlink()


def build_edge(scratch):
    paths = edge_paths(scratch)
    if not (paths["oft"] / "python" / "OpenFUSIONToolkit" / "TokaMaker" / "_core.py").is_file():
        unpack(OFT_URL, scratch / "oft")
    if not paths["mesh"].is_file():
        sys.exit(f"the Open FUSION Toolkit at {paths['oft']} carries no machine mesh at {paths['mesh']}")
    julia = paths["julia"] / "bin" / "julia"
    if not julia.is_file():
        unpack(JULIA_URL, scratch / "julia")
    gpec = paths["gpec"]
    if not (gpec / "Project.toml").is_file():
        gpec.mkdir(parents=True, exist_ok=True)
        for command in (["init", "--quiet"], ["fetch", "--quiet", "--depth", "1", GPEC_REPO, GPEC_COMMIT],
                        ["checkout", "--quiet", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(gpec), *command], check=True)
    env = dict(os.environ, JULIA_DEPOT_PATH=str(paths["depot"]))
    paths["depot"].mkdir(parents=True, exist_ok=True)
    if not (gpec / "Manifest.toml").is_file():
        subprocess.run([str(julia), f"--project={gpec}", "-e", GPEC_RESOLVE], env=env, check=True)
    for script in (GPEC_INSTALL, GPEC_CHECK):
        subprocess.run([str(julia), f"--project={gpec}", "-e", script], env=env, check=True)
    paths["ready"].write_text(GPEC_COMMIT + "\n")


def public_git_env():
    env = dict(os.environ)
    index = int(env.get("GIT_CONFIG_COUNT", "0"))
    for offset, prefix in enumerate(("git@github.com:", "ssh://git@github.com/")):
        env[f"GIT_CONFIG_KEY_{index + offset}"] = "url.https://github.com/.insteadOf"
        env[f"GIT_CONFIG_VALUE_{index + offset}"] = prefix
    env["GIT_CONFIG_COUNT"] = str(index + 2)
    return env


def build_lm(scratch):
    venv = scratch / "venvs" / "lm"
    python = venv / "bin" / "python"
    if not python.is_file():
        subprocess.run(["uv", "venv", str(venv), "--python", "3.12"], check=True)
    if subprocess.run([str(python), "-c", LM_IMPORTS], capture_output=True).returncode != 0:
        overrides = scratch / "venvs" / "lm-overrides.txt"
        overrides.write_text("\n".join(LM_OVERRIDES) + "\n")
        subprocess.run(["uv", "pip", "install", "--python", str(python), "--torch-backend", "cu130", *LM_PACKAGES,
                        "--override", str(overrides)], env=public_git_env(), check=True)
    subprocess.run([str(python), "-c", LM_IMPORTS], check=True)


def fetch_models(scratch, models, env=None):
    subprocess.run([str(scratch / "venvs" / "lm" / "bin" / "python"), "-c", LM_FETCH, *models],
                   env=dict(os.environ, **(env or {})), check=True)


def validated_lm_models(models):
    if not isinstance(models, dict) or not models:
        raise ValueError("lm_models must map model ids to pinned commit hashes")
    for repo, revision in models.items():
        if (not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
                or any(part in (".", "..") for part in repo.split("/"))
                or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)):
            raise ValueError("invalid model id or unpinned model revision")
    return models


def prepare_lm_assets(scratch, models):
    """Download only task-declared immutable base models, without host-home cache."""
    models = validated_lm_models(models)
    root = scratch / "model_cache"
    root.mkdir(parents=True, exist_ok=True)
    fetch_models(scratch, list(models), {"HF_HOME": str(root),
                 "EUREKA_LM_REVISIONS": json.dumps(models)})
    return root


def seed_lm_assets(source, destination, models):
    """Seed a new cache with pinned base weights only; never copy tokens or run state."""
    models = validated_lm_models(models)
    source, destination = Path(source).resolve(), Path(destination)
    for repo, revision in models.items():
        name = "models--" + repo.replace("/", "--")
        approved = source / "hub" / name
        snapshot = approved / "snapshots" / revision
        if not snapshot.is_dir() or snapshot.is_symlink():
            raise RuntimeError("the pinned base-model snapshot is missing")
        target = destination / "hub" / name
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".base-", dir=destination) as d:
            staged = Path(d)
            out = staged / "snapshots" / revision
            out.mkdir(parents=True)
            found = False
            for path in sorted(snapshot.rglob("*")):
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(approved.resolve()) or not resolved.is_file() and not resolved.is_dir():
                    raise RuntimeError("base-model file escapes its approved repository")
                if path.is_dir():
                    if path.is_symlink():
                        raise RuntimeError("model directory links are forbidden")
                    continue
                rel = path.relative_to(snapshot)
                if path.suffix not in {".safetensors", ".json", ".txt", ".jinja", ".tiktoken", ".model"}:
                    continue
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(resolved, dst)
                except OSError:
                    shutil.copyfile(resolved, dst)
                found |= path.suffix == ".safetensors"
            if not found or not (out / "config.json").is_file():
                raise RuntimeError("the pinned model has no config or safe weight shards")
            (staged / "refs").mkdir()
            (staged / "refs" / "main").write_text(revision)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise RuntimeError("base-model cache must be fresh")
            os.replace(staged, target)


def potential_file(scratch=None):
    manifest_path=domains_dir()/'chemistry/models/model.json'
    metadata=json.loads(manifest_path.read_text())
    path=Path(os.environ.get('AIMNET2_MODEL_PATH') or manifest_path.with_name('aimnet2_rxn.jpt'))
    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['sha256']:
        raise RuntimeError('AIMNet2-rxn potential is missing or differs from the original pinned scientific model')
    return path.resolve()


def dreams_token():
    return Path(os.environ.get("DREAMS_TOKEN_FILE") or Path.home() / ".config" / "dreams" / "globus_tokens.json")


def authorize_dreams(scratch, simulator):
    token = dreams_token()
    if token.is_file():
        return
    if not sys.stdin.isatty():
        sys.exit(f"no Globus token at {token}; run this command once in an interactive terminal to authorize "
                 "access to the DREAMS archive")
    print(f"no Globus token at {token}; open the URL printed below in a browser, log in, and paste the code here")
    subprocess.run([str(scratch / "venvs" / "dreams" / "bin" / "python"), "-c", DREAMS_LOGIN, str(simulator)],
                   env=dict(os.environ, DREAMS_TOKEN_FILE=str(token)), check=True)


def build(domain, scratch_dir=""):
    scratch = scratch_path(scratch_dir)
    if domain == "computer-science" and not os.environ.get("HF_TOKEN"):
        sys.exit(LM_TOKEN)
    tasks = sorted((domains_dir() / domain).rglob("task.toml"))
    if not tasks:
        raise ValueError(f"no tasks found for domain {domain!r}")
    images = []
    for task in tasks:
        images += [name for name in task_images(tomllib.loads(task.read_text())) if name not in images]
    for image in images:
        build_image(domain, scratch, image)
    if domain == "neuroscience":
        names = {tomllib.loads(path.read_text())["metadata"]["simulator"]["name"]
                 for path in (domains_dir() / domain).glob("*/task.toml")}
        if "c302" in names:
            build_body(scratch)
        if "tribe" in names:
            build_tribe(scratch)
        if "c302-network" in names:
            build_c302_network(scratch)
    if domain == "astrophysics":
        build_archive(scratch, "camels")
        build_archive(scratch, "dreams")
        tasks = sorted((domains_dir() / domain).glob("*/task.toml"))
        names = {task: tomllib.loads(task.read_text())["metadata"]["simulator"]["name"] for task in tasks}
        authorize_dreams(scratch, next(task.parent / "simulator" / "simulator.py" for task in tasks
                                       if names[task].startswith("dreams-")))
    if domain == "fusion":
        build_torax(scratch)
        build_edge(scratch)
    if domain == "computer-science":
        fetch_models(scratch, LM_MODELS)

    simulators = {tomllib.loads(task.read_text())["metadata"]["simulator"]["name"] for task in tasks}
    for family in ("hydrology", "aimnet2"):
        if family in simulators:
            build_archive(scratch, family)
    if "aimnet2" in simulators:
        potential_file(scratch)


def require_completed_verifiers(job_dir):
    paths = sorted(Path(job_dir).glob("*/result.json"))
    if not paths:
        raise RuntimeError(f"Harbor produced no trial result; see {job_dir}")
    for path in paths:
        result = json.loads(path.read_text())
        verifier = result.get("verifier_result")
        if not isinstance(verifier, dict) or not verifier.get("rewards"):
            error = (result.get("exception_info") or {}).get("exception_type", "IncompleteEvaluation")
            raise RuntimeError(f"Evaluation did not complete ({error}); see {path.parent}")


def run(domain, problem, model, judges, agent="codex", effort="xhigh", judge_effort="xhigh", gpu=0, rejudge="",
        scratch_dir="", jobs_dir="jobs", auth_mode="api", agent_timeout_sec=None, job_name="",
        verifier_timeout_sec=None, gpu_type="H100"):
    scratch = scratch_path(scratch_dir)
    if agent not in AGENTS:
        sys.exit(f"agent is one of {sorted(AGENTS)}")
    model = str(model)
    gpu = ",".join(map(str, gpu)) if isinstance(gpu, (list, tuple)) else str(gpu)
    judges = ",".join(judges) if isinstance(judges, (list, tuple)) else str(judges)
    pairs = [entry.split(":", 1) for entry in judges.split(",")]
    if any(len(pair) != 2 or pair[0] not in AGENTS or not pair[1] for pair in pairs):
        sys.exit(f"judges is a comma-separated list of agent:model with agent one of {sorted(AGENTS)}")
    try:
        validate_model_routes([(agent, model), *pairs])
    except ValueError as exc:
        sys.exit(str(exc))
    if auth_mode not in ("api", "subscription"):
        sys.exit("auth_mode must be api or subscription")
    active_pairs = pairs if rejudge else [(agent, model), *pairs]
    if auth_mode == "subscription":
        if any(name.startswith("litellm_proxy/") for _, name in active_pairs):
            sys.exit("subscription mode cannot use an API-key proxy model")
        os.environ["EUREKA_AUTH_MODE"] = "subscription"
    else:
        for scaffold, name in active_pairs:
            for key in required_keys(scaffold, name):
                if not os.environ.get(key):
                    sys.exit(f"export {key} first")

    task_dir = domains_dir() / domain / problem
    if not (task_dir / "task.toml").is_file():
        sys.exit(f"no problem {problem} under {domains_dir() / domain}")
    config = tomllib.loads((task_dir / "task.toml").read_text())
    if agent_timeout_sec is not None:
        agent_timeout_sec = int(agent_timeout_sec)
        if agent_timeout_sec <= 0:
            sys.exit("agent_timeout_sec must be positive")
    if verifier_timeout_sec is not None and int(verifier_timeout_sec) <= 0:
        sys.exit("verifier_timeout_sec must be positive")
    job_name = str(job_name or (time.strftime("%Y-%m-%d__%H-%M-%S") + "__" + secrets.token_hex(6)))
    if Path(job_name).name != job_name or job_name in (".", ".."):
        sys.exit("job_name must be a single safe directory name")
    if (Path(jobs_dir) / job_name).exists():
        sys.exit(f"refusing to reuse an existing job: {job_name}")
    simulator = config["metadata"]["simulator"]["name"]
    family = simulator.split("-")[0]
    first = config["metadata"]["deliverables"][0]

    if shutil.which("nvidia-container-cli") is None:
        if not config["metadata"].get("strict_network"):
            sys.exit("nvidia-container-cli is not on this node, so the sandbox cannot be limited to one card")
        if not os.environ.get("SLURM_JOB_ID"):
            sys.exit("Strict GPU tasks require an allocated Slurm node when nvidia-container-cli is unavailable")
        print("[launch] nvidia-container-cli is not on this node; the sandbox gets the GPUs through --nv and is "
              "limited to the job's cards by its device cgroup", flush=True)
    for index in gpu.split(","):
        query = subprocess.run(["nvidia-smi", "-i", index, "--query-gpu=name", "--format=csv,noheader"],
                               capture_output=True, text=True)
        card = query.stdout.strip() if query.returncode == 0 else ""
        if str(gpu_type) not in card:
            sys.exit(f"card {index} is {card or 'not readable by nvidia-smi'}, not an {gpu_type}")
    if simulator in ("c302", "c302-network") and shutil.which("java") is None:
        sys.exit("java is not on PATH; the c302 simulator runs jNeuroML with it")
    if simulator == "tribe" and shutil.which("uvx") is None:
        sys.exit("uvx is not on PATH; the TRIBE simulator transcribes audio through uvx whisperx")
    if simulator == "tribe" and not os.environ.get("HF_TOKEN"):
        sys.exit("export HF_TOKEN first; the TRIBE simulator reads text with the gated meta-llama/Llama-3.2-3B")
    if family == "lm" and not config["metadata"].get("lm_models") and not os.environ.get("HF_TOKEN"):
        sys.exit(LM_TOKEN)
    if simulator in ("c302", "c302-network"):
        build_c302_network(scratch)
    for image in task_images(config):
        if not (scratch / "sif" / image).is_file():
            build_image(domain, scratch, image)
    if simulator == "c302":
        build_body(scratch)
    if simulator == "tribe" and not ((scratch / "venvs" / "tribe" / "bin" / "python").is_file()
                                     and (scratch / "bin" / "ffmpeg").exists()):
        build_tribe(scratch)
    if family in ARCHIVE_PACKAGES:
        build_archive(scratch, family)
    if family == "aimnet2":
        potential_file(scratch)
    if family == "dreams":
        authorize_dreams(scratch, task_dir / "simulator" / "simulator.py")
    if family == "torax" and not (scratch / "venvs" / "torax" / "bin" / "python").is_file():
        build_torax(scratch)
    if simulator == "torax-edge" and not edge_ready(scratch):
        build_edge(scratch)

    if family == "lm":
        if not (scratch / "venvs" / "lm" / "bin" / "python").is_file():
            build_lm(scratch)
        models = config["metadata"].get("lm_models")
        lm_assets = prepare_lm_assets(scratch, models) if models else None
        if not models:
            fetch_models(scratch, LM_MODELS)

    rejudge_dir = ""
    if rejudge:
        earlier = Path(rejudge).resolve()
        if not (earlier / "artifacts" / "workspace" / first).is_file() \
                or not (earlier / "verifier" / "eval_results.json").is_file():
            sys.exit(f"{rejudge} holds no handed-in mechanisms or no evaluation to judge again")
        rejudge_dir = str(earlier)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proxy = f"http://127.0.0.1:{port}"
    if rejudge_dir:
        harbor_agent, flags = "nop", []
    else:
        harbor_agent, flags = AGENTS[agent], []
        options = native_agent_options(agent, proxy, effort, auth_mode)
        for name, value in options.items():
            if name == "extra_env":
                for key, setting in value.items():
                    flags.extend(["--ae", f"{key}={setting}"])
            else:
                setting = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
                flags.extend(["--ak", f"{name}={setting}"])

    env = dict(os.environ, NEURO_BODY_SANDBOX=str(scratch / "openworm_sandbox"), CUDA_VISIBLE_DEVICES=str(gpu),
               TQDM_DISABLE="1", OMP_NUM_THREADS="4", MPLBACKEND="Agg", DREAMS_TOKEN_FILE=str(dreams_token()),
               PATH=os.pathsep.join([str(scratch / "bin"), os.environ.get("PATH", "")]))
    env["EUREKA_AUTH_MODE"] = auth_mode
    if auth_mode == "subscription":
        # Subscription agents use explicit proxy markers, not ambient API keys.
        env.pop("ANTHROPIC_API_KEY", None)
        env.pop("OPENAI_API_KEY", None)
    # Harbor must use our explicit per-agent proxy markers in either billing
    # mode. Ambient CLI overrides can upload auth.json or force an OAuth login.
    for key in ("CODEX_AUTH_JSON_PATH", "CODEX_FORCE_AUTH_JSON", "CLAUDE_FORCE_OAUTH",
                "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN"):
        env.pop(key, None)
    run_root = None
    if config["metadata"].get("strict_network"):
        run_root = scratch / "runs" / job_name
        run_root.mkdir(parents=True, exist_ok=False)
        for key, name in (("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cuda"),
                          ("HF_HOME", "hf"), ("TORCH_HOME", "torch"), ("MPLCONFIGDIR", "matplotlib")):
            directory = run_root / name
            directory.mkdir()
            env[key] = str(directory)
        env["EUREKA_RUN_ROOT"] = str(run_root)
        if family == "lm" and config["metadata"].get("lm_models"):
            seed_lm_assets(lm_assets, run_root / "hf", config["metadata"]["lm_models"])
    if family == "aimnet2":
        env["AIMNET2_MODEL_PATH"] = str(potential_file(scratch))
    if family == "torax":
        paths = edge_paths(scratch)
        jax_cache = run_root / "jax_cache" if run_root else scratch / "jax_cache"
        for directory in (jax_cache, paths["meshes"]):
            directory.mkdir(parents=True, exist_ok=True)
        env.update(JAX_PLATFORMS="cuda,cpu", JAX_COMPILATION_CACHE_DIR=str(jax_cache),
                   XLA_PYTHON_CLIENT_PREALLOCATE="false", FUSION_OFT_THREADS="4", OFT_ROOTPATH=str(paths["oft"]),
                   TOKAMAKER_MESH=str(paths["mesh"]), TOKAMAKER_MESH_DIR=str(paths["meshes"]),
                   GPEC_PROJECT=str(paths["gpec"]), GPEC_THREADS="4", JULIA_DEPOT_PATH=str(paths["depot"]),
                   PATH=os.pathsep.join([str(paths["julia"] / "bin"), env["PATH"]]))
    if not (PACKAGE / "domains").is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PACKAGE.parent), os.environ.get("PYTHONPATH")]))
    task = task_dir.relative_to(Path.cwd()) if task_dir.is_relative_to(Path.cwd()) else task_dir
    command = [sys.executable, "-P", "-c", "from harbor.cli.main import app; app()", "run",
               "-p", str(task), "-a", harbor_agent, "-m", model, *flags,
               "-e", "eurekabench.environment:Sandbox",
               "--ek", f"sif_dir={scratch / 'sif'}", "--ek", f"agent={agent}", "--ek", f"model={model}",
               "--ek", f"proxy_port={port}", "--ek", f"judges={judges}", "--ek", f"judge_effort={judge_effort}",
               "--ek", f"gpu={gpu}", "--ek", f"gpu_type={gpu_type}", "--ek", f"rejudge={rejudge_dir}",
               "--ek", f"venvs_dir={scratch / 'venvs'}",
               "--job-name", job_name, "-o", str(jobs_dir),
               "--n-attempts", "1", "--max-retries", "0", "--n-concurrent", "1"]
    if agent_timeout_sec is not None:
        command.extend(["--agent-timeout-multiplier", str(agent_timeout_sec / config["agent"]["timeout_sec"]),
                        "--ek", f"agent_timeout_sec={agent_timeout_sec}"])
    if verifier_timeout_sec is not None:
        command.extend(["--verifier-timeout-multiplier",
                        str(int(verifier_timeout_sec) / config["verifier"]["timeout_sec"])])
    code = subprocess.run(command, env=env).returncode
    if code:
        sys.exit(code)

    try:
        require_completed_verifiers(Path(jobs_dir, job_name))
    except RuntimeError as error:
        sys.exit(str(error))

    for stdout in sorted(Path(jobs_dir, job_name).glob("*/verifier/test-stdout.txt")):
        print(stdout.parent.parent)
        lines = stdout.read_text().splitlines()
        if SCORES_LINE in lines:
            print("\n".join(lines[lines.index(SCORES_LINE):]))


PRESETS = {
    "luna": {"agent": "codex", "model": "gpt-6-luna", "effort": "low", "seconds": 14400},
    "astra": {"agent": "codex", "model": "gpt-6.2-astra", "effort": "max", "seconds": 14400},
    "fable": {"agent": "claude-code", "model": "claude-fable-5-2", "effort": "max", "seconds": 14400},
}


JUDGES = "codex:gpt-6.2-sol,claude-code:claude-opus-5-5"


def jobs_dir():
    bundled = Path(__file__).resolve().parent / "domains"
    return Path.cwd() / "jobs" if bundled.is_dir() else PACKAGE.parent / "jobs"


def archive_probe_code():
    return """import importlib.util,json,sys,tempfile
spec=importlib.util.spec_from_file_location('archive_setup',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
with tempfile.TemporaryDirectory(prefix='dreams_access_') as directory:
    archive=module.DreamsSimulator(data_dir=directory)
    info=archive.list_simulations();params=archive.get_params()
    names=info['simulations']
    if not names or info['n_simulations'] != len(names):
        raise RuntimeError('archive returned an empty or inconsistent simulation listing')
    if params['n_simulations'] < len(names):
        raise RuntimeError('archive parameter table is incomplete')
    cdm=sys.argv[2] in ('dreams-cdm-mw','dreams-cdm-mw-trees')
    catalog=archive.get_group_catalog(names[0],**({'kind':'nbody'} if cdm else {}))
    if catalog['n_groups'] < 0:
        raise RuntimeError('archive catalogue has no valid group-count header')
    print(json.dumps({'archive_access':'verified','simulations':len(names),'catalog':'read'}))
"""


def choose_gpus(rows, visible=None):
    """Select only cards in the allocation, accepting Slurm indices or UUIDs."""
    tokens = [v.strip() for v in (visible or "").split(",") if v.strip()]
    def memory_mib(row):
        try:
            return int(row[3].strip().split()[0])
        except (IndexError, ValueError):
            return 0

    cards = [{"index": str(row[0]).strip(), "name": row[1].strip(),
              "uuid": row[2].strip(), "memory_mib": memory_mib(row)}
             for row in rows if len(row) >= 3]
    if tokens:
        selected = []
        for token in tokens:
            matches = [card for card in cards if token == card["index"] or card["uuid"].startswith(token)]
            if len(matches) != 1:
                raise ValueError(f"Allocated GPU {token!r} cannot be identified unambiguously")
            if matches[0] not in selected:
                selected.append(matches[0])
        cards = selected
    h100 = [card for card in cards if "H100" in card["name"].upper()]
    if h100:
        return {"gpu": h100[0]["index"], "gpu_type": "H100", "cards": [h100[0]]}
    with_48gb = [card for card in cards if 45_000 <= card["memory_mib"] < 50_000]
    for card in with_48gb:
        pair = [candidate for candidate in with_48gb if candidate["name"] == card["name"]]
        if len(pair) >= 2:
            pair = pair[:2]
            return {"gpu": ",".join(item["index"] for item in pair),
                    "gpu_type": card["name"], "cards": pair}
    raise ValueError("This task requires one allocated H100 or two matching 48 GB GPUs")


def detect_gpus():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"],
                            check=True, text=True, capture_output=True, timeout=15)
    rows = list(csv.reader(result.stdout.splitlines()))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allocated = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
    if allocated:
        ids = [value.strip() for value in allocated.split(",") if value.strip()]
        allowed = [row for row in rows if row[0].strip() in ids or
                   any(row[2].strip().startswith(value) for value in ids if value.startswith("GPU-"))]
        if len(allowed) != len(ids):
            # The scheduler can also renumber NVML itself: e.g. STEP_GPUS=6,
            # CUDA_VISIBLE_DEVICES=0, and NVML exposes only index 0. Accept this
            # only when the complete visible inventory matches the allocation.
            count = str(os.environ.get("SLURM_GPUS_ON_NODE", ""))
            tokens = [value.strip() for value in (visible or "").split(",") if value.strip()]
            logical = [str(i) for i in range(len(rows))]
            if len(rows) == len(ids) and count == str(len(rows)) and tokens == logical \
                    and [row[0].strip() for row in rows] == logical:
                allowed = rows
            else:
                raise ValueError("Slurm's GPU allocation cannot be mapped to nvidia-smi; refusing to guess")
        tokens = [value.strip() for value in (visible or "").split(",") if value.strip()]
        # Some Slurm cgroups renumber CUDA devices while NVML keeps physical indices.
        if tokens == [str(i) for i in range(len(allowed))]:
            visible = ",".join(row[2].strip() for row in allowed)
        rows = allowed
    selected = choose_gpus(rows, visible)
    # UUIDs stay stable across CUDA/NVML index renumbering.
    selected["gpu"] = ",".join(card["uuid"] for card in selected["cards"])
    return selected


def require_compute():
    if not os.environ.get("SLURM_JOB_ID") or "login" in socket.gethostname().lower():
        raise RuntimeError("Use an allocated GPU compute node; this command does not allocate or submit jobs")
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        raise RuntimeError("CUDA_VISIBLE_DEVICES is empty; refusing to select unallocated node GPUs")
    return detect_gpus()


def make_plan(preset, repeats=1, hardware=None, *, task="fusion/arc-tokamak", auth="subscription",
              overrides=None, judges=JUDGES, judge_effort="max", rejudge=None):
    settings = dict(PRESETS[preset], **(overrides or {}))
    if rejudge:
        if repeats != 1:
            raise ValueError("--rejudge requires --repeats 1; it reuses one existing submission")
        settings["seconds"] = 0
    validate_model_routes([(settings["agent"], settings["model"]),
                           *(entry.split(":", 1) for entry in judges.split(","))])
    return {
        "task": task, "preset": preset, **settings,
        "auth_mode": auth, "web_search": "live, filtered; no direct network egress",
        "stages": ["mechanism_discovery", "scientific_constraints",
                   "predictive_evaluation", "scientific_insights"],
        "stage_actions": {"mechanism_discovery": "reuse" if rejudge else "run",
                          "scientific_constraints": "run",
                          "predictive_evaluation": "reuse" if rejudge else "run",
                          "scientific_insights": "run"},
        "rejudge": str(rejudge) if rejudge else None, "starts_scientist": not bool(rejudge),
        "judges": [{"agent": agent, "model": model, "effort": judge_effort}
                   for agent, model in (entry.split(":", 1) for entry in judges.split(","))],
        "max_agent_model_requests": 1000, "independent_repeats": repeats,
        "reuse_history": False, "resume_previous_trial": False, "api_key_fallback": False,
        "hardware": hardware or "auto-detect one H100 or two matching 48 GB cards inside the allocation",
        "starts_experiment": False,
    }


def research_budgets(config, requested_seconds, rejudge=False):
    if rejudge:
        return None, 0, []
    stages = config.get("metadata", {}).get("stages", [])
    if not stages:
        return int(requested_seconds), int(requested_seconds), []
    first = int(stages[0]["timeout_sec"])
    if int(requested_seconds) != first:
        raise ValueError("staged tasks use their declared stage budgets; --hours must match the first stage")
    total = int(config["agent"]["timeout_sec"])
    if total < sum(int(stage["timeout_sec"]) for stage in stages):
        raise ValueError("aggregate agent budget is shorter than its declared stages")
    return None, total, [{"name": stage["name"], "timeout_sec": int(stage["timeout_sec"])} for stage in stages]


def remaining_allocation_seconds():
    result = subprocess.run(["squeue", "--noheader", "--jobs", os.environ["SLURM_JOB_ID"], "--format=%L"],
                            check=True, text=True, capture_output=True, timeout=15)
    value = result.stdout.strip()
    if value.upper() == "UNLIMITED":
        return None
    days, clock = value.split("-", 1) if "-" in value else ("0", value)
    fields = [int(part) for part in clock.split(":")]
    if len(fields) == 2:
        fields.insert(0, 0)
    if len(fields) != 3 or not str(days).isdigit():
        raise RuntimeError("Cannot determine the allocation's remaining time")
    return int(days) * 86400 + fields[0] * 3600 + fields[1] * 60 + fields[2]


def credential_checks(auth="subscription", pairs=()):
    # Presence/expiry only: --check never refreshes or contacts a provider.
    if auth == "subscription":
        from eurekabench import subscription
        agents = list(dict.fromkeys(agent for agent, _ in pairs)) or ["codex", "claude-code"]
        results = {}
        for agent in agents:
            login = "codex login" if agent == "codex" else "claude auth login"
            try:
                result = subscription.status(agent)
                ready = not result["refresh_required"] or result["refresh_available"]
                results[agent] = dict(result, present=True, ready=ready)
                if not ready:
                    results[agent].update(error="Subscription cannot refresh its expired or expiring login",
                                          action=f"Run {login} on the host, then repeat --check")
            except subscription.SubscriptionError as exc:
                # SubscriptionError is deliberately credential-free. Do not
                # expose raw stores, token values, or arbitrary exceptions.
                results[agent] = {"agent": agent, "present": False, "ready": False,
                                  "error": str(exc),
                                  "action": f"Run {login} on the host, then repeat --check"}
        return results
    return {key: {"present": bool(os.environ.get(key)), "ready": bool(os.environ.get(key)),
                  **({} if os.environ.get(key) else {"action": f"Export {key} on the host, then repeat --check"})}
            for agent, model in pairs for key in required_keys(agent, model)}


def check(task, scratch, hardware, auth, pairs):
    config = tomllib.loads((task / "task.toml").read_text())
    findings = {"gpu": hardware, "credentials": credential_checks(auth, pairs), "files": {}}
    paths = {"agent_image": scratch / "sif" / config["environment"]["docker_image"]}
    if config["metadata"]["simulator"]["name"].startswith("torax"):
        paths["simulator_python"] = scratch / "venvs/torax/bin/python"
    if config["metadata"]["simulator"]["name"] in ("c302", "c302-network"):
        paths["simulator_python"] = scratch / "venvs/c302/bin/python"
        findings["simulator_runtime_ready"] = c302_network_ready(scratch)
    if config["metadata"].get("verifier_image"):
        paths["verifier_image"] = scratch / "sif" / config["metadata"]["verifier_image"]
    for label, path in paths.items():
        findings["files"][label] = {"path": str(path), "exists": path.is_file()}
    if config['metadata']['simulator']['name'] in {'dreams-cdm-mw', 'dreams-cdm-mw-trees', 'dreams-wdm-mw', 'dreams-wdm-boxes'}:
        archive_python = scratch / 'venvs/dreams/bin/python'
        paths['simulator_python'] = archive_python
        findings['archive_credentials_present'] = dreams_token().is_file()
        ready = archive_python.is_file() and subprocess.run(
            [str(archive_python), '-c', ARCHIVE_IMPORTS['dreams']], capture_output=True,
            timeout=60).returncode == 0
        findings['simulator_runtime_ready'] = bool(ready and findings['archive_credentials_present'])
        findings['files']['simulator_python'] = {'path': str(archive_python), 'exists': archive_python.is_file()}
    if config["metadata"]["simulator"]["name"] == "hydrology":
        python = scratch / "venvs/hydrology/bin/python"
        paths["simulator_python"] = python
        findings["files"]["simulator_python"] = {"path": str(python), "exists": python.is_file()}
        findings["simulator_runtime_ready"] = python.is_file() and subprocess.run(
            [str(python), "-c", ARCHIVE_IMPORTS["hydrology"]], capture_output=True, timeout=120).returncode == 0
        weather = task / "simulator/data/weather.npz"
        dataset = task / "simulator/data/dataset.json"
        findings["files"]["weather"] = {"path": str(weather), "exists": weather.is_file()}
        findings["files"]["weather_manifest"] = {"path": str(dataset), "exists": dataset.is_file()}
        if findings["simulator_runtime_ready"] and weather.is_file() and dataset.is_file():
            probe = ("import importlib.util,sys; from pathlib import Path; p=Path(sys.argv[1]); "
                     "s=importlib.util.spec_from_file_location('weather_preflight',p/'simulator/data.py'); "
                     "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                     "data,meta=m.load_weather(p/'simulator/data'); "
                     "assert len(data['basin_id'])==671 and meta['n_withheld']==80")
            findings["weather_verified"] = subprocess.run(
                [str(python), "-c", probe, str(task)], capture_output=True, timeout=120).returncode == 0
        else:
            findings["weather_verified"] = False
        findings["simulator_runtime_ready"] = bool(findings["simulator_runtime_ready"] and findings["weather_verified"])

    if config['metadata']['simulator']['name']=='aimnet2':
        python=scratch/'venvs/aimnet2/bin/python'
        findings['files']['simulator_python']={'path':str(python),'exists':python.is_file()}
        findings['simulator_runtime_ready']=python.is_file() and subprocess.run(
            [str(python),'-c',ARCHIVE_IMPORTS['aimnet2']],capture_output=True,timeout=120).returncode==0
        try:
            model=potential_file(scratch)
            findings['files']['potential']={'path':str(model),'exists':True,'checksum_verified':True}
        except (OSError,RuntimeError):
            findings['files']['potential']={'exists':False,'checksum_verified':False}
            findings['simulator_runtime_ready']=False
    findings["apptainer"] = shutil.which("apptainer")
    findings["starts_experiment"] = False
    return findings


def prepare(task, scratch):
    configure_build_cache(scratch)
    config = tomllib.loads((task / "task.toml").read_text())
    simulator = config["metadata"]["simulator"]["name"]
    if simulator.startswith("camels"):
        build_archive(scratch, "camels")
    if config["metadata"]["simulator"]["name"] == "hydrology":
        build_archive(scratch, "hydrology")
    if config['metadata']['simulator']['name']=='aimnet2':
        build_archive(scratch,'aimnet2')
        potential_file(scratch)
    if config["metadata"]["simulator"]["name"] in ("c302", "c302-network"):
        build_c302_network(scratch)
    if config["metadata"]["simulator"]["name"] == "c302":
        build_body(scratch)
    for name in task_images(config):
        if not (scratch / "sif" / name).is_file():
            build_image(task.relative_to(domains_dir()).parts[0], scratch, name)
    if config["metadata"].get("lm_models"):
        build_lm(scratch)
        prepare_lm_assets(scratch, config["metadata"]["lm_models"])
    if config["metadata"]["simulator"]["name"].startswith("torax"):
        build_torax(scratch)
    if simulator == "torax-edge":
        build_edge(scratch)
    if simulator == "tribe":
        build_tribe(scratch)
    if config['metadata']['simulator']['name'] in {'dreams-cdm-mw', 'dreams-cdm-mw-trees', 'dreams-wdm-mw', 'dreams-wdm-boxes'}:
        build_archive(scratch, 'dreams')
        authorize_dreams(scratch, task / 'simulator/simulator.py')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=PRESETS, default="luna")
    p.add_argument("--domain", default="fusion")
    p.add_argument("--problem", default="arc-tokamak")
    p.add_argument("--agent", choices=("codex", "claude-code"))
    p.add_argument("--model")
    p.add_argument("--effort", choices=("minimal", "low", "medium", "high", "xhigh", "max"))
    p.add_argument("--hours", type=float, help="Scientist budget; all public benchmark agents default to4 hours")
    p.add_argument("--verifier-hours", type=float,
                   help="Optional total evaluation+judge timeout override; default task.toml")
    p.add_argument("--judges", default=JUDGES, help="Comma-separated agent:model pairs")
    p.add_argument("--judge-effort", default="max", choices=("low", "medium", "high", "xhigh", "max"))
    p.add_argument("--auth", default="subscription", choices=("subscription", "api"),
                   help="Explicit billing route; never silently switches to API keys")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--plan", "--dry-run", action="store_true", help="Print configuration only (default)")
    actions.add_argument("--check", action="store_true", help="Check GPU/files/credential presence; no model calls")
    actions.add_argument("--prepare", action="store_true", help="Build images/dependencies only; no agent/judge")
    actions.add_argument("--authorize-data", action="store_true", help="Set up and verify this task's official data access, without a GPU or model call")
    actions.add_argument("--launch", action="store_true", help="Start discovery, predictive evaluation and judges")
    p.add_argument("--rejudge", type=Path,
                   help="Reuse an existing trial's submission/evaluation and run fresh judges only")
    p.add_argument("--repeats", type=int, default=1, help="Independent sequential trials; supports 1000 or more")
    p.add_argument("--scratch-dir", type=Path,
                   default=Path("/tmp") / getpass.getuser() / "eurekabench")
    p.add_argument("--jobs-dir", type=Path, default=jobs_dir())
    return p


def trial_main(argv=None):
    args = parser().parse_args(argv)
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    if args.rejudge and args.repeats != 1:
        raise SystemExit("--rejudge requires --repeats 1; it reuses one existing submission")
    if Path(args.domain).name!=args.domain or args.domain in ("", ".", ".."):
        raise SystemExit("--domain must be a directory name")
    parts=args.problem.split("/")
    if Path(args.problem).is_absolute() or any(p in ("", ".", "..") for p in parts) or "\\" in args.problem:
        raise SystemExit("--problem must be a safe relative task path")
    base=domains_dir()/args.domain
    task=base.joinpath(*parts)
    if not task.resolve().is_relative_to(base.resolve()) or any(base.joinpath(*parts[:i]).is_symlink() for i in range(1,len(parts)+1)):
        raise SystemExit("task path must not escape its domain or follow links")
    if not (task / "task.toml").is_file():
        raise SystemExit(f"Task not found: {task}")
    overrides = {key: getattr(args, key) for key in ("agent", "model", "effort") if getattr(args, key)}
    if args.hours is not None:
        if not 0 < args.hours <= 4:
            raise SystemExit("--hours must be positive and no greater than4 in EurekaBench")
        overrides["seconds"] = max(1, int(args.hours * 3600))
    pairs = [entry.split(":", 1) for entry in args.judges.split(",")]
    if any(len(pair) != 2 or pair[0] not in ("codex", "claude-code") or not pair[1] for pair in pairs):
        raise SystemExit("--judges expects comma-separated codex:model or claude-code:model")
    settings = dict(PRESETS[args.preset], **overrides)
    config = tomllib.loads((task / "task.toml").read_text())
    if args.rejudge:
        args.rejudge = args.rejudge.resolve()
        required_artifacts = (args.rejudge / "artifacts/workspace" / config["metadata"]["deliverables"][0],
                              args.rejudge / "verifier/eval_results.json")
        if any(not path.is_file() for path in required_artifacts):
            raise SystemExit("--rejudge requires an existing trial with its handed-in mechanism and eval_results.json")
        settings["seconds"] = 0
    try:
        timeout_override, research_seconds, research_stages = research_budgets(config, settings["seconds"], bool(args.rejudge))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    verifier_seconds = int(config["verifier"]["timeout_sec"])
    if args.verifier_hours is not None:
        if not 0 < args.verifier_hours < float("inf"):
            raise SystemExit("--verifier-hours must be positive and finite")
        verifier_seconds = max(7200, int(args.verifier_hours * 3600))
    if not args.rejudge:
        pairs.insert(0, [settings["agent"], settings["model"]])
    try:
        validate_model_routes(pairs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.auth == "subscription" and any(model.startswith("litellm_proxy/") for _, model in pairs):
        raise SystemExit("Subscription mode cannot use a litellm_proxy model; choose --auth api explicitly")
    plan_args = dict(task=f"{args.domain}/{args.problem}", auth=args.auth, overrides=overrides,
                     judges=args.judges, judge_effort=args.judge_effort, rejudge=args.rejudge)
    if args.authorize_data:
        if config['metadata']['simulator']['name'] not in {'dreams-cdm-mw', 'dreams-cdm-mw-trees', 'dreams-wdm-mw', 'dreams-wdm-boxes'}:
            raise SystemExit('--authorize-data is available for the DREAMS archive task')
        scratch = args.scratch_dir.resolve()
        build_archive(scratch, 'dreams')
        authorize_dreams(scratch, task / 'simulator/simulator.py')
        smoke = archive_probe_code()
        subprocess.run([str(scratch / 'venvs/dreams/bin/python'), '-c', smoke,
                        str(task / 'simulator/simulator.py'), config['metadata']['simulator']['name']], check=True)
        print(json.dumps({'task': f'{args.domain}/{args.problem}', 'data_access_verified': True,
                          'model_calls': 0, 'starts_experiment': False}))
        return
    if not (args.launch or args.check or args.prepare):
        plan = make_plan(args.preset, args.repeats, **plan_args)
        plan.update(verifier_timeout_sec=verifier_seconds, research_timeout_sec=research_seconds,
                    research_stages=research_stages)
        print(json.dumps(plan, indent=2))
        return
    os.environ["EUREKA_AUTH_MODE"] = args.auth
    hardware = require_compute()
    scratch = args.scratch_dir.resolve()
    if args.prepare:
        prepare(task, scratch)
        print(json.dumps(check(task, scratch, hardware, args.auth, pairs), indent=2))
        return
    findings = check(task, scratch, hardware, args.auth, pairs)
    if args.check:
        print(json.dumps(findings, indent=2))
        return
    if (not findings["apptainer"] or not all(item["exists"] for item in findings["files"].values())
            or not findings.get("simulator_runtime_ready", True)):
        raise SystemExit("Environment not prepared. Run --prepare first (no model calls).")
    unavailable = [name for name, result in findings["credentials"].items() if not result.get("ready", False)]
    if unavailable:
        raise SystemExit("Credentials are not ready: " + ", ".join(unavailable)
                         + ". Use --check for login or environment-variable instructions.")
    args.jobs_dir.mkdir(parents=True, exist_ok=True)
    reserve = verifier_seconds
    required = research_seconds + reserve + int(config["environment"].get("build_timeout_sec", 600))
    for repetition in range(1, args.repeats + 1):
        remaining = remaining_allocation_seconds()
        if remaining is not None and remaining < required:
            raise SystemExit(f"Allocation has {remaining}s left, but this trial requires {required}s "
                             f"({research_seconds}s scientist + {reserve}s verifier + setup).")
        unique = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(8)
        name = f"{args.problem.replace(chr(47), chr(95)*2)}-{args.preset}-{unique}-r{repetition:04d}"
        plan = make_plan(args.preset, 1, hardware, **plan_args)
        plan.update(run_id=name, repetition=repetition, starts_experiment=True,
                    verifier_timeout_sec=verifier_seconds, research_timeout_sec=research_seconds,
                    research_stages=research_stages)
        (args.jobs_dir / f"{name}.plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        run(args.domain, args.problem, settings["model"], args.judges,
                   agent=settings["agent"], effort=settings["effort"], judge_effort=args.judge_effort,
                   gpu=hardware["gpu"], gpu_type=hardware["gpu_type"], scratch_dir=str(scratch),
                   jobs_dir=str(args.jobs_dir), auth_mode=args.auth,
                   rejudge=str(args.rejudge) if args.rejudge else "",
                   agent_timeout_sec=timeout_override,
                   job_name=name, verifier_timeout_sec=verifier_seconds)


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments and arguments[0] in ("build", "run"):
        return fire.Fire({"build": build, "run": run}, command=arguments)
    return trial_main(arguments)


if __name__ == "__main__":
    main()

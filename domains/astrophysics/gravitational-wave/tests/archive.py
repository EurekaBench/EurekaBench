"""Trusted standalone archive factory; never mounted into submission workers."""
from pathlib import Path
import importlib.util


def BasicCamelsBlackBox(data_dir=None, **settings):
    location = Path(__file__).resolve().parents[1] / "simulator" / "simulator.py"
    spec = importlib.util.spec_from_file_location("trusted_agwb_archive", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BasicCamelsBlackBox(data_dir=data_dir, **settings)

"""Trusted numerical worker; no scorer, test set or target parameters are installed here."""
import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import scipy
import torch
from gpu import gpu_policy
from hbv import HBV
from mechanism_contract import validate_data, validate_result


def main(source="/submission/mechanism.py", inputs="/input/records.npz",
         output="/output/recovered.npz", cpu=False):
    if not cpu:
        gpu_policy(torch)
    torch.set_num_threads(4)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    with np.load(inputs, allow_pickle=False) as archive:
        data = validate_data({key: archive[key] for key in archive.files})
    print("EUREKA_HYDROLOGY_READY", flush=True)
    # The parent never imports this module, and no parent address space survives exec.
    spec = importlib.util.spec_from_file_location("submitted_mechanism", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = validate_result(module.recover(data), len(data["catchment"]), HBV.PARAM_RANGES)
    with open(output, "xb") as stream:
        np.savez(stream, recovered=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/submission/mechanism.py")
    parser.add_argument("--inputs", default="/input/records.npz")
    parser.add_argument("--output", default="/output/recovered.npz")
    parser.add_argument("--cpu", action="store_true", help="native fixture only; the production sandbox never passes this")
    main(**vars(parser.parse_args()))

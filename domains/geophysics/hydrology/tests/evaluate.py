"""Trusted four-metric scorer; submitted Python only runs in the input-only sandbox."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import time
import numpy as np
import torch
import sys
_SIMULATOR_SOURCE = Path(os.environ.get("EUREKA_SIMULATOR_SOURCE", str(Path(__file__).resolve().parents[1] / "simulator")))
sys.path[:0] = [str(_SIMULATOR_SOURCE.parent / "environment"), str(_SIMULATOR_SOURCE)]
from hbv import HBV
from gpu import gpu_policy
from mechanism_contract import ContractFailure, read_source, validate_source, validate_data, validate_result
from mechanism_sandbox import Sandbox, SandboxInfrastructureError

PROBLEM = 'hydrology'
PACKAGE_ROOT = Path(__file__).resolve().parent
MODEL = HBV()
PARAM_NAMES = MODEL.PARAM_NAMES
LOW = np.array([MODEL.PARAM_RANGES[n][0] for n in PARAM_NAMES])
HIGH = np.array([MODEL.PARAM_RANGES[n][1] for n in PARAM_NAMES])
SPAN = HIGH - LOW
SETS = ('reverse_engineering','generalisation')
WARMUP = 365
MIDPOINT_ERROR = 0.25
CONSTRAINED = 0.05
PA_MEASURES = (('PA1','reverse_engineering','parameters'),('PA2','reverse_engineering','streamflow'),
               ('PA3','generalisation','parameters'),('PA4','generalisation','streamflow'))
PA_IDS = tuple(pid for pid,_,_ in PA_MEASURES)
HELDOUT_SHA256 = '1d10051b2a4c167194f1b683f20b0f2a38107f4866f09c71518bbcdf78a06770'
EXPECTED_FINGERPRINT = 'e5accc7eba35a0f5'
RECOVER_TIMEOUT = 14400  # Preserve the original100 *72s *2 hard deadline, never shorten it silently.


def read_test_set():
    path=PACKAGE_ROOT/'test_set/heldout.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=HELDOUT_SHA256:raise SandboxInfrastructureError('held-out archive checksum mismatch')
    manifest=json.loads((path.parent/'manifest.json').read_text())
    config_digest=hashlib.sha256(json.dumps(manifest['config'],sort_keys=True).encode()).hexdigest()[:16]
    if manifest.get('fingerprint')!=EXPECTED_FINGERPRINT or config_digest!=EXPECTED_FINGERPRINT:
        raise SandboxInfrastructureError('held-out configuration/fingerprint mismatch')
    with np.load(path,allow_pickle=False) as archive:data={k:archive[k] for k in archive.files}
    try:
        for name in SETS:
            n=manifest['sets'][name]
            if n!=100 or data[f'{name}_params'].shape!=(n,15):raise ValueError('parameter target shape mismatch')
            validate_data(handed_over(data,name))
            for field in ('params','test_prcp','test_pet','test_tmean'):
                if not np.isfinite(data[f'{name}_{field}']).all():raise ValueError('nonfinite trusted data')
        hidden=set(manifest['catchments']['withheld'])
        if not set(data['generalisation_catchment'])<=hidden:raise ValueError('generalisation partition mismatch')
        if set(data['reverse_engineering_catchment'])&hidden:raise ValueError('reverse-engineering partition mismatch')
    except (KeyError,ValueError,TypeError) as exc:
        raise SandboxInfrastructureError(f'invalid held-out data: {exc}') from exc
    return data,manifest


def submission_errors(directory):
    failures=[]
    for name in ('mechanism.py','mechanism.md','experiment.log'):
        p=directory/name
        try:
            info=p.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size==0:failures.append(f'missing or unsafe {name}')
        except OSError:failures.append(f'missing or unreadable {name}')
    total=0
    for p in directory.rglob('*'):
        try:info=p.lstat()
        except OSError:failures.append('submission changed while being inspected');continue
        if stat.S_ISREG(info.st_mode):
            total+=info.st_size
            if info.st_nlink!=1:failures.append('submission contains multiply linked files')
        elif not stat.S_ISDIR(info.st_mode):failures.append('submission contains links or special files')
    if total>1024**3:failures.append('submission exceeds1GiB')
    return sorted(set(failures))


def handed_over(test_set, name):
    return {"catchment": test_set[f"{name}_catchment"],
            "date": test_set[f"{name}_train_date"],
            "prcp": test_set[f"{name}_train_prcp"],
            "tmean": test_set[f"{name}_train_tmean"],
            "pet": test_set[f"{name}_train_pet"],
            "streamflow": test_set[f"{name}_train_streamflow"]}

def simulate(prcp, pet, tmean, params, device):
    par = {n: torch.tensor(np.asarray(params, dtype=np.float64)[:, k], dtype=torch.float64,
                           device=device) for k, n in enumerate(PARAM_NAMES)}
    with torch.no_grad():
        out = MODEL.simulate(torch.tensor(prcp, dtype=torch.float64, device=device),
                             torch.tensor(pet, dtype=torch.float64, device=device),
                             torch.tensor(tmean, dtype=torch.float64, device=device),
                             par)
    return out["streamflow"].cpu().numpy()

def nse(pred, truth):
    return 1.0 - ((pred - truth) ** 2).mean(axis=1) / np.maximum(truth.var(axis=1),
                                                                1e-30)

def summarise(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return {"min": float(v.min()), "q25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "q75": float(np.percentile(v, 75)),
            "max": float(v.max()), "mean": float(v.mean())}

def clip01(value):
    return float(min(1.0, max(0.0, float(value))))

def parameter_block(recovered, truth, crlb):
    # the absolute error in units of each parameter's range, averaged over the 15
    # parameters and the records; 1 at an exact recovery, 0 at the error of naming the
    # middle of every range. A value that is not a number is as wrong as a value can be
    rec = np.asarray(recovered, dtype=np.float64)
    error = np.abs(rec - truth) / SPAN
    error = np.where(np.isfinite(error), error, 1.0)
    mae = float(error.mean())
    signed = np.where(np.isfinite(rec), (rec - truth) / SPAN, 0.0)
    constrained = np.asarray(crlb) <= CONSTRAINED
    within = np.isfinite(rec) & (rec >= LOW) & (rec <= HIGH)
    return {"score": round(clip01(1.0 - mae / MIDPOINT_ERROR), 4),
            "mae": round(mae, 6),
            "per_record_mae": summarise(error.mean(axis=1)),
            "per_parameter_mae": {n: round(float(error[:, k].mean()), 6)
                                  for k, n in enumerate(PARAM_NAMES)},
            "per_parameter_bias": {n: round(float(signed[:, k].mean()), 6)
                                   for k, n in enumerate(PARAM_NAMES)},
            "constrained_share": round(float(constrained.mean()), 4),
            "constrained_mae": (round(float(error[constrained].mean()), 6)
                                if constrained.any() else None),
            "within_range_share": round(float(within.mean()), 4)}

def streamflow_block(test_set, name, recovered, truth, device):
    # the recovered and the true parameters are both run over the test window from the
    # same initial storages, and the first year of that window is warm-up for both, so
    # the comparison is between the two models and nothing else
    forcing = [test_set[f"{name}_test_{k}"] for k in ("prcp", "pet", "tmean")]
    q_rec = simulate(*forcing, np.asarray(recovered, dtype=np.float64), device)[:, WARMUP:]
    q_true = simulate(*forcing, truth, device)[:, WARMUP:]
    values = nse(q_rec, q_true)
    values = np.where(np.isfinite(values), values, 0.0)
    clipped = np.clip(values, 0.0, 1.0)
    return {"score": round(float(clipped.mean()), 4),
            "nse": summarise(values),
            "share_above_0.5": round(float(np.mean(values >= 0.5)), 4),
            "per_record_nse": [round(float(v), 4) for v in values]}

def pa_scores(sets):
    scores = {}
    for pid, name, metric in PA_MEASURES:
        block = (sets.get(name) or {}).get(metric) or {}
        scores[pid] = round(float(block.get("score") or 0.0), 4)
    return scores


def main(mechanism,output,image=None,device=None,recover_timeout=RECOVER_TIMEOUT,sandbox_factory=Sandbox):
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.unlink(missing_ok=True)
    started=time.monotonic()
    recover_timeout=float(recover_timeout)
    if not np.isfinite(recover_timeout) or recover_timeout<=0:
        raise ValueError('recover timeout must be positive and finite')
    recover_timeout=max(7200.,recover_timeout)
    report={'problem':PROBLEM,'evaluation_complete':True,'submission_valid':False,
            'pa_scores':dict.fromkeys(PA_IDS,0.),'predictive_accuracy_total':4,'failures':[],
            'recover_timeout_sec':max(7200.,float(recover_timeout))}
    path=Path(mechanism)
    report['failures']=submission_errors(path.parent)
    source=None
    if not report['failures']:
        try:source=read_source(path);validate_source(source)
        except (ContractFailure,OSError,UnicodeError) as exc:report['failures'].append(str(exc))
    if not report['failures']:
        if device is None:
            try:device=gpu_policy(torch)['device']
            except RuntimeError as exc:raise SandboxInfrastructureError(str(exc)) from exc
        test_set,manifest=read_test_set()
        report['test_set_fingerprint']=manifest['fingerprint']
        runner=sandbox_factory(image or os.environ.get('EUREKA_AGENT_IMAGE',''))
        report['sets']={}
        try:
            # One frozen source is used throughout; every recover call execs a new interpreter.
            for name in SETS:
                data=handed_over(test_set,name)
                recovered,seconds=runner.recover(source,data,recover_timeout)
                recovered=validate_result(recovered,len(data['catchment']),HBV.PARAM_RANGES)
                replay,replay_seconds=runner.recover(source,data,recover_timeout)
                replay=validate_result(replay,len(data['catchment']),HBV.PARAM_RANGES)
                if not np.array_equal(recovered,replay):raise ContractFailure('recover changes across fresh identical calls')
                truth=test_set[f'{name}_params']
                block={'recover_seconds':round(seconds,3),'replay_seconds':round(replay_seconds,3),
                       'parameters':parameter_block(recovered,truth,test_set[f'{name}_crlb'])}
                # These trusted forward simulations never import submitted code.
                block['streamflow']=streamflow_block(test_set,name,recovered,truth,device)
                report['sets'][name]=block
        except (ContractFailure,TimeoutError) as exc:
            report['failures'].append(str(exc))
        if not report['failures']:
            report['submission_valid']=True
            report['pa_scores']=pa_scores(report['sets'])
    report['predictive_accuracy']=round(float(np.mean(list(report['pa_scores'].values()))),4)
    report['wall_clock_seconds']=round(time.monotonic()-started,3)
    # Infrastructure exceptions propagate above this point and leave no normal score.
    fd,temporary=tempfile.mkstemp(dir=output.parent,prefix='.hydrology-report-',suffix='.json')
    try:
        with os.fdopen(fd,'w') as stream:json.dump(report,stream,indent=2,allow_nan=False)
        os.replace(temporary,output)
    finally:Path(temporary).unlink(missing_ok=True)
    print(json.dumps({'submission_valid':report['submission_valid'],'pa_scores':report['pa_scores'],
                      'failures':report['failures']}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mechanism',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--image')
    parser.add_argument('--recover-timeout',type=float,default=RECOVER_TIMEOUT)
    main(**vars(parser.parse_args()))

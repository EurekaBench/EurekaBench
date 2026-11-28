import hashlib
import functools
import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import pickle
import re
import time
from pathlib import Path

import numpy as np


MODEL_REPO = "facebook/tribev2"
CHECKPOINT_NAME = "best.ckpt"

# the suffixes tribev2 accepts, one argument of get_events_dataframe each
INPUT_KINDS = {
    "text_path": {".txt"},
    "audio_path": {".wav", ".mp3", ".flac", ".ogg"},
    "video_path": {".mp4", ".avi", ".mkv", ".mov", ".webm"},
}

# the events dataframe carries the path of the file on this side of the bind mount
HOST_COLUMNS = ("filepath",)


class TribeSimulator:
    def __init__(self, export_dir=".", export_prefix=None, workspace_dir=None,
                 workspace_prefix="/workspace", work_dir=None, cache_dir=None,
                 device="auto", bridge_key=""):
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.export_prefix = export_prefix or str(self.export_dir)
        self.workspace_dir = Path(workspace_dir or self.export_dir)
        self.workspace_prefix = workspace_prefix
        self.work_dir = Path(work_dir or tempfile.mkdtemp(prefix="tribe-session-"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir or self.work_dir / "features")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.work_dir.resolve().is_relative_to(self.workspace_dir.resolve()):
            raise ValueError("TRIBE work/cache directory must be private, outside the workspace")
        if not self.cache_dir.resolve().is_relative_to(self.work_dir.resolve()):
            raise ValueError("TRIBE feature cache must belong to this session")
        self.lock=threading.RLock();self._used_names=set();self.bridge_key=bridge_key
        self._output_fd=os.open(self.export_dir,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        self._workspace_fd=os.open(self.workspace_dir,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        self.device = device
        self.model = None

    def check_name(self,output_name):
        name=str(output_name)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}",name):raise ValueError('invalid output_name')
        base=name;counter=1
        while name in self._used_names:name=f'{base}_{counter}';counter+=1
        self._used_names.add(name);return name

    def publish(self,source,name):
        os.replace(source,name,dst_dir_fd=self._output_fd)

    def resolve(self,input_path):
        given=str(input_path);prefix=self.workspace_prefix.rstrip('/')
        if given.startswith(prefix+'/'):relative=given[len(prefix)+1:]
        elif given.startswith('/'):raise ValueError('input_path must be inside '+prefix)
        else:relative=given
        parts=relative.split('/')
        if not parts or any(x in ('','.','..') for x in parts):raise ValueError('invalid workspace path')
        suffix=Path(parts[-1]).suffix.lower();argument=next((key for key,allowed in INPUT_KINDS.items() if suffix in allowed),None)
        if argument is None:raise ValueError('unsupported input suffix')
        directory=os.dup(self._workspace_fd);fd=None;temporary=None
        try:
            for part in parts[:-1]:
                child=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=directory);os.close(directory);directory=child
            fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=directory)
            info=os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size>2*1024**3:raise ValueError('input must be a regular private file no larger than2GiB')
            destination=self.work_dir/'inputs';destination.mkdir(exist_ok=True)
            out_fd,temporary=tempfile.mkstemp(dir=destination,suffix=suffix);digest=hashlib.sha256();total=0
            with os.fdopen(out_fd,'wb') as out:
                while True:
                    chunk=os.read(fd,1024*1024)
                    if not chunk:break
                    total+=len(chunk)
                    if total>2*1024**3:raise ValueError('input grew beyond2GiB')
                    digest.update(chunk);out.write(chunk)
            snapshot=destination/(digest.hexdigest()+suffix)
            if snapshot.exists():os.unlink(temporary)
            else:os.replace(temporary,snapshot)
            temporary=None
            return snapshot,argument
        finally:
            if fd is not None:os.close(fd)
            os.close(directory)
            if temporary is not None:Path(temporary).unlink(missing_ok=True)

    def load_model(self):
        if self.model is None:
            from tribev2 import TribeModel
            self.model = TribeModel.from_pretrained(
                MODEL_REPO, checkpoint_name=CHECKPOINT_NAME,
                cache_folder=str(self.cache_dir), device=self.device)
        return self.model

    def events_for(self, path, argument, transcribe=True):
        stat = path.stat()
        key = hashlib.sha1(f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{int(transcribe)}"
                           .encode()).hexdigest()[:16]
        cached = self.work_dir / f"events_{key}.pkl"
        if cached.is_file():
            with open(cached, "rb") as f:
                return pickle.load(f)
        if transcribe or argument == "text_path":
            events = self.load_model().get_events_dataframe(**{argument: str(path)})
        else:
            # an input with nothing spoken in it has no words to recover
            import pandas as pd
            from tribev2.demo_utils import get_audio_and_text_events
            frame = pd.DataFrame([{"type": "Video" if argument == "video_path"
                                   else "Audio", "filepath": str(path), "start": 0,
                                   "timeline": "default", "subject": "default"}])
            events = get_audio_and_text_events(frame, audio_only=True)
        with open(cached, "wb") as f:
            pickle.dump(events, f)
        return events

    def get_events(self, input_path, output_name="events", transcribe=True):
        name = self.check_name(output_name)
        path, argument = self.resolve(input_path)
        t0 = time.time()
        events = self.events_for(path, argument, transcribe)
        table = events.drop(columns=[c for c in HOST_COLUMNS if c in events.columns])
        out = self.work_dir / f"{name}.csv"
        table.to_csv(out, index=False)
        self.publish(out,f"{name}.csv")
        counts = table["type"].value_counts().to_dict()
        return {"file": f"{self.export_prefix}/{name}.csv",
                "input": str(input_path),
                "n_events": int(len(table)),
                "events_per_type": {str(k): int(v) for k, v in counts.items()},
                "columns": [str(c) for c in table.columns],
                "seconds": round(time.time() - t0, 1)}

    def simulate(self, input_path, output_name="run1", transcribe=True):
        name = self.check_name(output_name)
        path, argument = self.resolve(input_path)
        model = self.load_model()
        t0 = time.time()
        events = self.events_for(path, argument, transcribe)
        predicted, segments = model.predict(events=events, verbose=False)
        t = np.asarray([float(s.start) for s in segments], dtype=float)
        order = np.argsort(t, kind="stable")
        t, bold = t[order], np.asarray(predicted, dtype=np.float32)[order]
        np.savez(self.work_dir / f"{name}.npz", t=t, bold=bold)
        self.publish(self.work_dir/f"{name}.npz",f"{name}.npz")
        return {"file": f"{self.export_prefix}/{name}.npz",
                "input": str(input_path),
                "arrays": {"t": list(t.shape), "bold": list(bold.shape)},
                "units": {"t": "s", "bold": "z-scored, arbitrary units"},
                "tr_s": float(model.data.TR),
                "n_timesteps": int(bold.shape[0]),
                "n_vertices": int(bold.shape[1]),
                "summary": {"min": float(bold.min()), "max": float(bold.max()),
                            "mean": float(bold.mean()), "std": float(bold.std())},
                "seconds": round(time.time() - t0, 1)}


    def evaluate(self,key,inputs):
            if not isinstance(key,str) or not self.bridge_key or not secrets.compare_digest(key,self.bridge_key):
                raise ValueError("request rejected")
            if not isinstance(inputs,dict) or any(k!="mechanisms" or v!="/workspace/mechanisms" for k,v in inputs.items()):
                raise ValueError("unexpected evaluation input")
            tests=Path(os.environ["EUREKA_SESSION"])/"tests"
            output=self.work_dir/"evaluation"
            output.mkdir(parents=True,exist_ok=True)
            mechanism=self.export_dir.parent/"mechanisms/mechanism.py"
            with self.lock:
                command=[sys.executable,str(tests/"evaluate.py"),f"--mechanism={mechanism}",f"--output={output/'results.json'}"]
                code=subprocess.run(command,cwd=tests,timeout=172800).returncode
                if code or not (output/"results.json").is_file():raise RuntimeError(f"evaluation exited{code}; see simulator log")
                return json.loads((output/"results.json").read_text())



class Simulator(TribeSimulator):
    def __init__(self, export_dir, export_prefix, work_dir, bridge_key=""):
        super().__init__(export_dir=export_dir, export_prefix=export_prefix,
                         workspace_dir=Path(export_dir).parent, workspace_prefix="/workspace",
                         work_dir=work_dir, cache_dir=None, device="auto", bridge_key=bridge_key)
        self.load_model()


COMMANDS = ("get_events", "simulate")


def _serialized(method):
    @functools.wraps(method)
    def call(self,*args,**kwargs):
        with self.lock:return method(self,*args,**kwargs)
    return call

for _method in COMMANDS:
    setattr(TribeSimulator,_method,_serialized(getattr(TribeSimulator,_method)))
VERIFIER_COMMANDS=COMMANDS+("evaluate",)

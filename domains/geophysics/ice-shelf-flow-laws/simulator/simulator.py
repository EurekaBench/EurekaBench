"""Verifier-only equation parser relay. No agent-facing methods or data paths."""
import os
import secrets
import sys
import tempfile
import threading
from pathlib import Path
session_tests = Path(os.environ.get("EUREKA_SESSION", str(Path(__file__).resolve().parents[1]))) / "tests"
sys.path.insert(0,str(session_tests))
from equation_sandbox import Sandbox,ContractFailure
COMMANDS=()
VERIFIER_COMMANDS=("compile_equations",)

class Simulator:
    def __init__(self,export_dir,export_prefix,work_dir,bridge_key=""):
        self.work_dir=Path(work_dir);self.work_dir.mkdir(parents=True,exist_ok=True)
        self.bridge_key=bridge_key;self.lock=threading.Lock()
    def compile_equations(self,key,source):
        if not isinstance(key,str) or not self.bridge_key or not secrets.compare_digest(key,self.bridge_key):
            raise ValueError("request rejected")
        if not isinstance(source,str) or len(source.encode())>1024*1024:
            return {"valid":False,"error":"equations.py exceeds1MiB or is not text"}
        with self.lock,tempfile.TemporaryDirectory(prefix="equation_parse_",dir=self.work_dir) as d:
            path=Path(d)/"equations.py";path.write_text(source)
            try:
                result=Sandbox(Path(os.environ["EUREKA_AGENT_IMAGE"])).invoke(path,{"operation":"compile"},7200)
            except ContractFailure as exc:return {"valid":False,"error":str(exc)}
            return {"valid":True,"program":result}

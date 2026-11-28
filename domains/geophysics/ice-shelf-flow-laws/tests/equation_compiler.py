"""Compile only the sealed numeric syntax; never import the submitted module."""
import hashlib
import json
from pathlib import Path
from equation_program import validate_source

def main():
    source=Path('/input/equations.py').read_text()
    try:
        validate_source(source)
        out={'ok':True,'result':{'source':source,'sha256':hashlib.sha256(source.encode()).hexdigest()}}
    except Exception as exc:
        out={'ok':False,'error':str(exc)}
    Path('/output/response.json').write_text(json.dumps(out,allow_nan=False))

if __name__=='__main__':main()

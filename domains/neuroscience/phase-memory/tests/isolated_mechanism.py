"""Trusted proxy for one immutable submission snapshot; never imports it."""
import tempfile
from pathlib import Path
import numpy as np
from mechanism_sandbox import Sandbox,ContractFailure,_read_regular


def wire(props):
    return {key:value.tolist() if isinstance(value,np.ndarray) else list(value) if isinstance(value,tuple) else value for key,value in props.items()}

class IsolatedMechanism:
    def __init__(self,source,image,predict_timeout=7200,fit_timeout=7200):
        self.directory=tempfile.TemporaryDirectory(prefix="phase-memory-mechanism-")
        self.source=Path(self.directory.name)/"mechanism.py"
        try:self.source.write_bytes(_read_regular(Path(source),1024*1024))
        except (OSError,ValueError) as exc:self.close();raise ContractFailure(str(exc)) from exc
        self.sandbox=Sandbox(Path(image));self.predict_timeout=max(7200,float(predict_timeout));self.fit_timeout=max(7200,float(fit_timeout))
        meta=self.sandbox.invoke(self.source,{'operation':'validate'},self.predict_timeout)
        self.INPUTS=tuple(meta['inputs']);self.COEFFS=tuple(meta['coeffs'])
    def predict(self,props,coeffs):
        result=self.sandbox.invoke(self.source,{'operation':'predict','props':wire(props),'coeffs':list(coeffs)},self.predict_timeout)
        expected=(props['stim'].shape[0],len(props['t']))
        if not isinstance(result,dict) or set(result)!={'headswing','turn'}:raise ContractFailure('invalid prediction fields')
        out={name:np.asarray(value,dtype=float) for name,value in result.items()}
        if any(a.shape!=(expected if name=='headswing' else (expected[0],)) or not np.isfinite(a).all() for name,a in out.items()):raise ContractFailure('non-finite or malformed prediction')
        return out
    def fit_coeffs(self,props,signals,coeffs):
        result=self.sandbox.invoke(self.source,{'operation':'fit','props':wire(props),'signals':wire(signals),'coeffs':list(coeffs)},self.fit_timeout)
        if not isinstance(result,list) or len(result)!=len(self.COEFFS) or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) for x in result):
            raise ContractFailure('coefficient count changed or returned non-finite values')
        self.fitted_coeffs=tuple(result)
        return result
    def close(self):
        self.directory.cleanup()

"""Load only a sealed numeric program, never a submitted Python module."""
import hashlib
import os
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from equation_program import EquationContractError, NumericProgram
from equation_sandbox import Sandbox, ContractFailure


def validate_interface(interface):
    if not isinstance(interface,dict) or set(interface)!={'field_names','f1_terms','f2_terms'}:
        raise EquationContractError('interface.json must contain field_names, f1_terms and f2_terms')
    names=interface['field_names']
    if not isinstance(names,list) or not 4<=len(names)<=128 or names[:3]!=['u','v','h'] or any(not isinstance(n,str) or not n.isidentifier() or n.startswith('_') for n in names) or len(set(names))!=len(names):
        raise EquationContractError('field_names must start with u,v,h, then unique unknown field names (at most128 total)')
    if any(type(interface[k]) is not int or interface[k]!=3 for k in ('f1_terms','f2_terms')):
        raise EquationContractError('each momentum equation needs3 additive terms')
    return len(names)


def probe_program(program, n_fields):
    import jax
    import jax.numpy as jnp
    import numpy as np
    gov,front=program.function('gov_eqn'),program.function('front_eqn')
    x=jnp.array([[-.6,-.3],[.1,.4],[.5,.6],[.8,-.2]])
    nb=jnp.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
    scale=[jnp.zeros(5),jnp.ones(5)]
    weights=jnp.arange(2*n_fields,dtype=x.dtype).reshape(2,n_fields)/100+.1
    def functions(params):
        net=lambda points: 2.+points@params
        return gov(net,x,scale),front(net,x,nb,scale)
    try:
        results=functions(weights)
        for result,term_count in zip(results,(7,4)):
            if not isinstance(result,tuple) or len(result)!=2 or result[0].shape!=(4,2) or result[1].shape!=(4,term_count):
                raise EquationContractError('equation output shapes do not match the interface')
            if any(not np.isfinite(np.asarray(a)).all() for a in result):
                raise EquationContractError('equations are non-finite on regular analytic fields')
        for which in (0,1):
            gradient=jax.grad(lambda p:jnp.sum(functions(p)[which][0]))(weights)
            if not np.isfinite(np.asarray(gradient)).all():raise EquationContractError('equations must be differentiable with respect to net parameters')
    except EquationContractError:raise
    except (ValueError,TypeError,AttributeError,IndexError,KeyError) as exc:
        raise EquationContractError('equation interface or differentiation failed: '+str(exc)) from exc
    return SimpleNamespace(gov_eqn=gov,front_eqn=front)


def load_equations(path, interface):
    n_fields=validate_interface(interface)
    url=os.environ.get('EUREKA_SIMULATOR_URL')
    key=os.environ.get('EUREKA_SIMULATOR_KEY')
    if not url or not key:raise RuntimeError('the authenticated verifier equation parser is unavailable')
    from equation_sandbox import _read_regular
    source=_read_regular(Path(path),1024*1024).decode()
    body=json.dumps({'method':'compile_equations','params':{'key':key,'source':source}}).encode()
    request=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=7200) as response:
        reply=json.loads(response.read())
    if not isinstance(reply,dict) or not reply.get('success'):
        raise RuntimeError('isolated equation parser failed: '+str(reply.get('error')))
    compiled=reply['result']
    if not compiled.get('valid'):
        raise EquationContractError(compiled.get('error','invalid numeric equations'))
    result=compiled['program']
    if not isinstance(result,dict) or set(result)!={'source','sha256'} or hashlib.sha256(result['source'].encode()).hexdigest()!=result['sha256']:
        raise RuntimeError('isolated numeric compiler returned an invalid program')
    return probe_program(NumericProgram(result['source']),n_fields)


import ast
import math
import operator
from types import SimpleNamespace

MAX_SOURCE=1024*1024
MAX_NODES=20000
MAX_ITERATIONS=10000

class EquationContractError(ValueError):
    pass

_ALLOWED_NODES={
    'Module','Import','ImportFrom','alias','FunctionDef','arguments','arg','Return',
    'Assign','AnnAssign','AugAssign','Expr','For','If','Pass','Assert','Raise',
    'Name','Load','Store','Constant','Tuple','List','Dict','Subscript','Slice',
    'Attribute','Call','keyword','BinOp','UnaryOp','Compare','BoolOp','IfExp',
    'Lambda','ListComp','comprehension','Starred',
    'Add','Sub','Mult','Div','FloorDiv','Pow','Mod','MatMult','USub','UAdd','Not',
    'Eq','NotEq','Lt','LtE','Gt','GtE','And','Or','BitAnd','BitOr','BitXor','Invert'
}
_BIN={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,
      ast.FloorDiv:operator.floordiv,ast.Pow:operator.pow,ast.Mod:operator.mod,ast.MatMult:operator.matmul,
      ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor}
_UNARY={ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_,ast.Invert:operator.invert}
_CMP={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}
_ARRAY_METHODS={'reshape','transpose','sum','mean','max','min','astype','squeeze','ravel','flatten','clip','repeat','take','diagonal'}
_JNP=set('array asarray zeros zeros_like ones ones_like full full_like arange linspace eye identity stack hstack vstack dstack column_stack concatenate reshape transpose swapaxes moveaxis squeeze expand_dims broadcast_to broadcast_arrays tile repeat take take_along_axis where select clip minimum maximum abs fabs sign sqrt cbrt square power exp expm1 log log1p log2 log10 sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh arcsinh arccosh arctanh sum prod mean std var min max amin amax all any dot matmul einsum tensordot outer inner vdot cross trace diag diagonal diff gradient pad cumsum cumprod nan_to_num isfinite isnan isinf logical_and logical_or logical_not logical_xor floor ceil round rint mod fmod remainder divide multiply add subtract negative reciprocal real imag conj sort argsort argmin argmax float16 float32 float64 int16 int32 int64 bool_ pi e inf newaxis'.split())
_JAX=set('vjp jvp vmap grad value_and_grad jacfwd jacrev hessian jit checkpoint remat'.split())
_LAX=set('add sub mul div max min pow integer_pow abs neg sign sqrt rsqrt exp expm1 log log1p sin cos tanh logistic clamp select cond switch stop_gradient fori_loop scan dynamic_slice dynamic_update_slice slice slice_in_dim dynamic_slice_in_dim index_in_dim dynamic_index_in_dim concatenate broadcast_in_dim reshape transpose rev reduce_sum reduce_max reduce_min dot_general convert_element_type'.split())
_NN=set('relu sigmoid softplus soft_sign silu swish gelu elu selu leaky_relu hard_sigmoid hard_silu softmax log_softmax normalize'.split())
_LINALG=set('norm inv solve det slogdet eigh eigvalsh svd cholesky pinv qr matrix_power'.split())


def validate_source(source):
    if not isinstance(source,str) or len(source.encode())>MAX_SOURCE:
        raise EquationContractError('equations.py exceeds 1 MiB')
    try:tree=ast.parse(source)
    except (SyntaxError,RecursionError) as exc:raise EquationContractError('invalid equations.py syntax') from exc
    nodes=list(ast.walk(tree))
    if len(nodes)>MAX_NODES:raise EquationContractError('equations.py is too complex')
    for node in nodes:
        if type(node).__name__ not in _ALLOWED_NODES:
            raise EquationContractError('unsupported numeric syntax: '+type(node).__name__)
        if isinstance(node,ast.Name) and node.id.startswith('__') or isinstance(node,ast.Attribute) and node.attr.startswith('_'):
            raise EquationContractError('private attributes and introspection are forbidden')
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            if node not in tree.body:raise EquationContractError('imports must be at module top level')
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or '']
            if isinstance(node,ast.ImportFrom) and node.level or any(name!='jax' and not name.startswith('jax.') for name in names):
                raise EquationContractError('equations.py may import only the numeric JAX interface')
        if isinstance(node,ast.FunctionDef) and node.name.startswith('__'):
            raise EquationContractError('private function names are forbidden')
        if isinstance(node,ast.Call) and (any(k.arg is None for k in node.keywords) or any(isinstance(a,ast.Starred) for a in node.args)):
            raise EquationContractError('expanded call arguments are unsupported')
    for name,count in [('gov_eqn',3),('front_eqn',4)]:
        definitions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
        if len(definitions)!=1 or len(definitions[0].args.args)!=count:
            raise EquationContractError(name+' has the wrong signature')
    return tree


class _Namespace:
    def __init__(self,values):self.values=values
    def get(self,key):
        if key not in self.values:raise EquationContractError('unsupported numeric operation: '+key)
        return self.values[key]

class _Callable:
    def __init__(self,fn):self.fn=fn
    def __call__(self,*args,**kwargs):return _seal(self.fn(*[_unseal(x) for x in args],**{k:_unseal(v) for k,v in kwargs.items()}))


class _Dtype(_Callable):
    pass

def _unseal(value):
    if isinstance(value,_Dtype):return value.fn
    if isinstance(value,list):return [_unseal(x) for x in value]
    if isinstance(value,tuple):return tuple(_unseal(x) for x in value)
    if isinstance(value,dict):return {k:_unseal(v) for k,v in value.items()}
    return value


def _seal(value):
    if isinstance(value,(_Callable,_Function)):return value
    if callable(value):return _Callable(value)
    if isinstance(value,tuple):return tuple(_seal(v) for v in value)
    if isinstance(value,list):return [_seal(v) for v in value]
    if isinstance(value,dict):return {k:_seal(v) for k,v in value.items()}
    return value

class _Scope:
    def __init__(self,parent=None):self.data={};self.parent=parent
    def get(self,key):
        if key in self.data:return self.data[key]
        if self.parent is not None:return self.parent.get(key)
        raise EquationContractError('unknown name: '+key)

class _Returned(Exception):
    def __init__(self,value):self.value=value

class _Function:
    def __init__(self,vm,node,scope):self.vm=vm;self.node=node;self.scope=scope;self.defaults=[vm.expr(x,scope) for x in node.args.defaults]
    def __call__(self,*args,**kwargs):
        names=[x.arg for x in self.node.args.args]
        if self.node.args.vararg or self.node.args.kwarg or self.node.args.kwonlyargs or self.node.args.posonlyargs:
            raise EquationContractError('variadic and keyword-only definitions are unsupported')
        if len(args)>len(names) or any(k not in names for k in kwargs):raise EquationContractError('invalid function arguments')
        scope=_Scope(self.scope)
        for name,value in zip(names,args):scope.data[name]=_seal(value)
        for name,value in kwargs.items():
            if name in scope.data:raise EquationContractError('duplicate argument')
            scope.data[name]=_seal(value)
        for i,value in enumerate(self.defaults):scope.data.setdefault(names[len(names)-len(self.defaults)+i],value)
        if any(n not in scope.data for n in names):raise EquationContractError('missing function argument')
        try:
            if isinstance(self.node,ast.Lambda):return self.vm.expr(self.node.body,scope)
            self.vm.block(self.node.body,scope)
        except _Returned as result:return result.value


class NumericProgram:
    def __init__(self,source):
        self.tree=validate_source(source)
        import jax
        import jax.numpy as jnp
        import numpy as np
        self.array_types=(jax.Array,jax.core.Tracer,np.ndarray)
        def namespace(module,names):return _Namespace({n:_seal(getattr(module,n)) for n in names if hasattr(module,n)})
        jnp_ns=namespace(jnp,_JNP);jnp_ns.values['linalg']=namespace(jnp.linalg,_LINALG)
        for name in ('float16','float32','float64','int16','int32','int64','bool_'):
            jnp_ns.values[name]=_Dtype(getattr(jnp,name))
        self.jax=namespace(jax,_JAX);self.jax.values.update(numpy=jnp_ns,lax=namespace(jax.lax,_LAX),nn=namespace(jax.nn,_NN))
        self.root=_Scope();self.root.data.update({n:_Callable(v) for n,v in {'range':range,'len':len,'min':min,'max':max,'abs':abs,'sum':sum,'enumerate':enumerate,'zip':zip,'int':int,'float':float,'bool':bool}.items()})
        self.root.data['ValueError']=_Callable(lambda message:EquationContractError(message))
        self.block(self.tree.body,self.root)

    def function(self,name):
        fn=self.root.get(name)
        if not isinstance(fn,(_Callable,_Function)):raise EquationContractError('missing function '+name)
        return fn

    def _attribute(self,value,name):
        if isinstance(value,_Namespace):return value.get(name)
        if isinstance(value,self.array_types):
            if name in {'shape','ndim','size','dtype','T'}:return getattr(value,name)
            if name in _ARRAY_METHODS:return _Callable(getattr(value,name))
            if name=='at':return _Index(value)
        if isinstance(value,_Update) and name in {'set','add','subtract','multiply','divide','min','max','power','get'}:
            return _Callable(getattr(value.value,name))
        raise EquationContractError('attribute access is restricted to numeric array operations: '+name)

    def expr(self,n,scope):
        if n is None:return None
        if isinstance(n,ast.Constant):
            if isinstance(n.value,(int,float,complex,str,bool,type(None))) or n.value is Ellipsis:return n.value
            raise EquationContractError('unsupported literal')
        if isinstance(n,ast.Name):return scope.get(n.id)
        if isinstance(n,(ast.Tuple,ast.List)):
            items=[self.expr(x,scope) for x in n.elts];return tuple(items) if isinstance(n,ast.Tuple) else items
        if isinstance(n,ast.Dict):return {self.expr(k,scope):self.expr(v,scope) for k,v in zip(n.keys,n.values)}
        if isinstance(n,ast.BinOp):return _BIN[type(n.op)](self.expr(n.left,scope),self.expr(n.right,scope))
        if isinstance(n,ast.UnaryOp):return _UNARY[type(n.op)](self.expr(n.operand,scope))
        if isinstance(n,ast.Attribute):return self._attribute(self.expr(n.value,scope),n.attr)
        if isinstance(n,ast.Slice):return slice(self.expr(n.lower,scope),self.expr(n.upper,scope),self.expr(n.step,scope))
        if isinstance(n,ast.Subscript):
            value,key=self.expr(n.value,scope),self.expr(n.slice,scope)
            if isinstance(value,_Index):return _Update(value.array.at[key])
            if not isinstance(value,(tuple,list,dict,*self.array_types)):raise EquationContractError('only numeric arrays and local containers can be indexed')
            return value[key]
        if isinstance(n,ast.Call):
            fn=self.expr(n.func,scope)
            if not isinstance(fn,(_Callable,_Function)):raise EquationContractError('calling this value is forbidden')
            return fn(*[self.expr(x,scope) for x in n.args],**{k.arg:self.expr(k.value,scope) for k in n.keywords})
        if isinstance(n,ast.Lambda):return _Function(self,n,scope)
        if isinstance(n,ast.IfExp):return self.expr(n.body if self.expr(n.test,scope) else n.orelse,scope)
        if isinstance(n,ast.Compare):
            left=self.expr(n.left,scope);result=True
            for index,(op,r) in enumerate(zip(n.ops,n.comparators)):
                right=self.expr(r,scope);result=_CMP[type(op)](left,right)
                if index<len(n.ops)-1 and not result:return result
                left=right
            return result
        if isinstance(n,ast.BoolOp):
            for x in n.values:
                result=self.expr(x,scope)
                if isinstance(n.op,ast.And) and not result or isinstance(n.op,ast.Or) and result:return result
            return result
        if isinstance(n,ast.ListComp):
            if len(n.generators)!=1 or n.generators[0].is_async:raise EquationContractError('unsupported comprehension')
            gen=n.generators[0];local=_Scope(scope);out=[]
            for i,item in enumerate(self.expr(gen.iter,scope)):
                if i>=MAX_ITERATIONS:raise EquationContractError('numeric loop exceeds its bound')
                self.assign(gen.target,item,local)
                if all(self.expr(c,local) for c in gen.ifs):out.append(self.expr(n.elt,local))
            return out
        raise EquationContractError('unsupported expression: '+type(n).__name__)

    def assign(self,target,value,scope):
        if isinstance(target,ast.Name):scope.data[target.id]=value;return
        if isinstance(target,(ast.Tuple,ast.List)):
            if len(target.elts)!=len(value):raise EquationContractError('invalid unpacking')
            for item,v in zip(target.elts,value):self.assign(item,v,scope)
            return
        raise EquationContractError('assignment is restricted to local names')

    def block(self,statements,scope):
        for n in statements:
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                if isinstance(n,ast.Import):
                    for a in n.names:
                        value=self.jax
                        for part in a.name.split('.')[1:]:value=value.get(part)
                        scope.data[a.asname or 'jax']=value if a.asname else self.jax
                else:
                    value=self.jax
                    for part in n.module.split('.')[1:]:value=value.get(part)
                    for a in n.names:scope.data[a.asname or a.name]=value.get(a.name)
            elif isinstance(n,ast.FunctionDef):
                fn=_Function(self,n,scope)
                for decorator in reversed(n.decorator_list):
                    wrapper=self.expr(decorator,scope)
                    if not isinstance(wrapper,(_Callable,_Function)):raise EquationContractError('invalid decorator')
                    fn=wrapper(fn)
                scope.data[n.name]=fn
            elif isinstance(n,ast.Assign):
                value=self.expr(n.value,scope)
                for target in n.targets:self.assign(target,value,scope)
            elif isinstance(n,ast.AnnAssign):
                if n.value is not None:self.assign(n.target,self.expr(n.value,scope),scope)
            elif isinstance(n,ast.AugAssign):self.assign(n.target,_BIN[type(n.op)](self.expr(n.target,scope),self.expr(n.value,scope)),scope)
            elif isinstance(n,ast.Expr):self.expr(n.value,scope)
            elif isinstance(n,ast.Return):raise _Returned(self.expr(n.value,scope))
            elif isinstance(n,ast.If):self.block(n.body if self.expr(n.test,scope) else n.orelse,scope)
            elif isinstance(n,ast.For):
                for i,value in enumerate(self.expr(n.iter,scope)):
                    if i>=MAX_ITERATIONS:raise EquationContractError('numeric loop exceeds its bound')
                    self.assign(n.target,value,scope);self.block(n.body,scope)
                self.block(n.orelse,scope)
            elif isinstance(n,ast.Assert):
                if not self.expr(n.test,scope):raise EquationContractError('equation assertion failed')
            elif isinstance(n,ast.Raise):
                error=self.expr(n.exc,scope)
                if not isinstance(error,EquationContractError):raise EquationContractError('unsupported exception')
                raise error
            elif not isinstance(n,ast.Pass):raise EquationContractError('unsupported statement')

class _Index:
    def __init__(self,array):self.array=array
class _Update:
    def __init__(self,value):self.value=value

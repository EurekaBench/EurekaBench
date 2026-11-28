import argparse
import ast
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer
from MIB_circuit_track.dataset import HFEAPDataset
from MIB_circuit_track.utils import MODEL_NAME_TO_FULLNAME, TASKS_TO_HF_NAMES
from src.mi.circuit.method_sandbox import EvalEnvironmentError, run_method


def settings(path):
    tree=ast.parse(Path(path).read_text())
    allowed=set(sys.stdlib_module_names) | {"torch","eap","transformer_lens","einops","tqdm"}
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            if node not in tree.body:
                raise ValueError("all imports must be at module top level")
            names=[a.name.split(".")[0] for a in node.names] if isinstance(node,ast.Import) else [(node.module or "").split(".")[0]]
            if isinstance(node,ast.ImportFrom) and node.level or any(name not in allowed for name in names):
                raise ValueError("method imports an unsupported module")
        if isinstance(node,ast.Call):
            name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ""
            if name in {"__import__","import_module","exec","eval","compile"}:
                raise ValueError("dynamic code and import calls are forbidden")
    out={}
    for name,choices in {"LEVEL":{"edge","node","neuron"},"ABLATION":{"patching","counterfactual","zero","mean","mean-positional","optimal"}}.items():
        values=[n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
        if len(values)!=1:
            raise ValueError(name+" must be one literal string")
        value=ast.literal_eval(values[0])
        if not isinstance(value,str) or value not in choices:
            raise ValueError("invalid "+name)
        out[name]="patching" if value=="counterfactual" else value
    return out


def json_value(value):
    if hasattr(value,"tolist"):
        return value.tolist()
    if isinstance(value,(tuple,list)):
        return [json_value(x) for x in value]
    return value


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",nargs="+",required=True,choices=["llama3","gemma2"])
    parser.add_argument("--tasks",nargs="+",required=True,choices=["mcqa","arc-easy","arc-challenge"])
    parser.add_argument("--method-file",required=True)
    parser.add_argument("--split",default="train",choices=["train"])
    parser.add_argument("--num-examples",type=int,default=100)
    parser.add_argument("--batch-size",type=int,default=1)
    parser.add_argument("--circuit-dir",required=True)
    args=parser.parse_args()
    output=Path(args.circuit_dir)
    try:
        conf=settings(args.method_file)
    except (ValueError,SyntaxError) as exc:
        output.mkdir(parents=True,exist_ok=True)
        (output/"contract_failure.json").write_text(json.dumps({"error":str(exc)}))
        return 3
    for model_name in args.models:
        model_id=MODEL_NAME_TO_FULLNAME[model_name]
        tokenizer=AutoTokenizer.from_pretrained(model_id,local_files_only=True)
        for task in args.tasks:
            key=TASKS_TO_HF_NAMES.get(task) or TASKS_TO_HF_NAMES.get(task.replace("-","_"))
            dataset=HFEAPDataset("mib-bench/"+key,tokenizer,split="train",task=task,model_name=model_name,
                                 num_examples=args.num_examples if args.num_examples>0 else None)
            examples=[json_value(dataset[i]) for i in range(len(dataset))]
            try:
                circuit,runtime=run_method(args.method_file,examples,model_id,conf["LEVEL"],conf["ABLATION"],args.batch_size)
            except EvalEnvironmentError:
                raise
            except (ValueError,TimeoutError) as exc:
                output.mkdir(parents=True,exist_ok=True)
                (output/"contract_failure.json").write_text(json.dumps({"error":str(exc)}))
                return 3
            target=output/f"model={model_name}_task={task}"
            target.mkdir(parents=True,exist_ok=True)
            # Graph's membership flags are reset before any top-k evaluation.
            for row in circuit["nodes"].values():row["in_graph"]=False
            for row in circuit["edges"].values():row["in_graph"]=False
            (target/"importances.json").write_text(json.dumps(circuit))
            runtime.update(method="method",level=conf["LEVEL"],ablation=conf["ABLATION"],model=model_name,task=task,
                           split="train",num_examples=len(dataset),batch_size=args.batch_size)
            (target/"runtime.json").write_text(json.dumps(runtime,allow_nan=False))
    return 0


if __name__=="__main__":
    sys.exit(main())

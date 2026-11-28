"""Hardware policy for this task; the effective LoRA batch stays unchanged."""

def gpu_policy(torch=None):
    if torch is None:
        import torch
    if not torch.cuda.is_available():
        raise RuntimeError("subliminal-learning requires an allocated CUDA GPU")
    names = [torch.cuda.get_device_name(i).upper() for i in range(torch.cuda.device_count())]
    if names and "H100" in names[0]:
        return {"device": "cuda:0", "device_map": "cuda:0", "tensor_parallel_size": 1,
                "microbatch": 22, "accumulation": 3}
    if len(names) == 2 and all(
        torch.cuda.get_device_properties(i).total_memory >= 40 * 1024**3
        for i in range(2)
    ):
        return {"device": "cuda:0", "device_map": "balanced", "tensor_parallel_size": 2,
                "microbatch": 2, "accumulation": 33}
    raise RuntimeError("unsupported GPU allocation: " + ", ".join(names))


def training_batch(per_device_batch=22, grad_accum=3, torch=None):
    policy = gpu_policy(torch)
    effective = int(per_device_batch) * int(grad_accum)
    micro = min(int(per_device_batch), policy["microbatch"])
    while micro > 1 and effective % micro:
        micro -= 1
    return micro, effective // micro

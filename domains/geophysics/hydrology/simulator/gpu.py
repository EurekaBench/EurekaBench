"""The same numerical code supports one H100 or two high-memory cards."""


def gpu_policy(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("hydrology requires an allocated CUDA GPU")
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names) == 1 and "H100" in names[0].upper():
        return {"device": "cuda:0", "devices": ["cuda:0"], "names": names}
    if len(names) == 2 and all(
        torch.cuda.get_device_properties(i).total_memory >= 40 * 1024**3
        for i in range(2)
    ):
        return {"device": "cuda:0", "devices": ["cuda:0", "cuda:1"], "names": names}
    raise RuntimeError(f"expected one H100 or two GPUs with at least 40 GiB each, received {names}")

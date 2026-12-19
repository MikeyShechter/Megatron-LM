"""Copy the model weights of the latest Megatron torch_dist checkpoint into a weights-only checkpoint.

    python clusterbot/export_weights.py <save dir> <out dir>

Keeps the model's tensors (bf16) and Transformer Engine's _extra_state; drops the optimizer state (fp32 main
weights, momentum) and the RNG and rerun state, which make up most of a full checkpoint. The output is laid out
like a Megatron save dir (latest_checkpointed_iteration.txt, iter_XXXXXXX/ with the original common.pt and
metadata.json). CPU only, one process. Prints the kept and dropped bytes per key prefix.
"""

import io
import os
import shutil
import sys
from collections import defaultdict

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.metadata import TensorStorageMetadata


def is_model(key):
    return not (key.startswith(("optimizer.", "rng_state", "rerun_state_machine")) or ".optimizer." in key)


def main():
    src, out = sys.argv[1], sys.argv[2]
    with open(os.path.join(src, "latest_checkpointed_iteration.txt")) as f:
        iteration = int(f.read().strip())
    name = f"iter_{iteration:07d}"

    metadata = FileSystemReader(os.path.join(src, name)).read_metadata()
    state, kept, dropped = {}, defaultdict(int), defaultdict(int)
    for key, m in metadata.state_dict_metadata.items():
        group = ".".join(key.split(".")[:2])
        if isinstance(m, TensorStorageMetadata):
            nbytes = m.size.numel() * m.properties.dtype.itemsize
            if is_model(key):
                state[key] = torch.empty(m.size, dtype=m.properties.dtype)
                kept[group] += nbytes
            else:
                dropped[group] += nbytes
        elif is_model(key) and key.endswith("_extra_state"):
            state[key] = io.BytesIO()
    for title, d in (("kept", kept), ("dropped", dropped)):
        print(f"[export_weights] {title}: {sum(d.values()) / 2**30:.2f} GiB")
        for g, b in sorted(d.items(), key=lambda x: -x[1])[:12]:
            print(f"    {b / 2**30:8.3f} GiB  {g}")

    dcp.load(state, storage_reader=FileSystemReader(os.path.join(src, name)))
    os.makedirs(os.path.join(out, name), exist_ok=True)
    dcp.save(state, storage_writer=FileSystemWriter(os.path.join(out, name)))
    for f in ("common.pt", "metadata.json"):
        if os.path.exists(os.path.join(src, name, f)):
            shutil.copy2(os.path.join(src, name, f), os.path.join(out, name, f))
    with open(os.path.join(out, "latest_checkpointed_iteration.txt"), "w") as f:
        f.write(f"{iteration}\n")
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    print(f"[export_weights] iteration {iteration}: {size / 2**30:.2f} GiB in {out}")


if __name__ == "__main__":
    main()

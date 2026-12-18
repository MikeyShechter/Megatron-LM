"""All-reduce test for a ClusterBot job: bash clusterbot/launch.sh clusterbot/nccl_test.py

Prints which host and GPU every rank got, checks that an all-reduce sums correctly, and measures
all-reduce bus bandwidth over all ranks and, with several nodes, inside each node.
"""

import os
import time

import torch
import torch.distributed as dist


def busbw(group, nbytes, iters=20):
    n = dist.get_world_size(group)
    x = torch.ones(nbytes // 2, dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        dist.all_reduce(x, group=group)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x, group=group)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return nbytes / dt * 2 * (n - 1) / n / 1e9, dt * 1e3


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    rank, world = dist.get_rank(), dist.get_world_size()
    per_node = int(os.environ["LOCAL_WORLD_SIZE"])
    nnodes = world // per_node

    info = [None] * world
    dist.all_gather_object(info, (os.uname().nodename, local, torch.cuda.get_device_name(local)))
    if rank == 0:
        print(f"[nccl_test] world {world} = {nnodes} nodes x {per_node} GPUs, NCCL {torch.cuda.nccl.version()}")
        for r, (host, lr, name) in enumerate(info):
            print(f"[nccl_test]   rank {r}: {host} local {lr} {name}")

    x = torch.full((1024,), float(rank + 1), device="cuda")
    dist.all_reduce(x)
    ok = bool(torch.all(x == world * (world + 1) / 2))
    oks = [None] * world
    dist.all_gather_object(oks, ok)
    if rank == 0:
        print(f"[nccl_test] all-reduce sum correct on all ranks: {all(oks)}")

    node_groups = [dist.new_group(list(range(n * per_node, (n + 1) * per_node))) for n in range(nnodes)]
    my_node_group = node_groups[rank // per_node]
    for mb in (8, 128, 1024):
        bw_all, ms_all = busbw(None, mb << 20)
        line = f"[nccl_test] {mb:5d} MB all-reduce: all {world} ranks {bw_all:7.1f} GB/s busbw ({ms_all:.2f} ms)"
        if nnodes > 1:
            bw_node, ms_node = busbw(my_node_group, mb << 20)
            line += f" | inside one node {bw_node:7.1f} GB/s ({ms_node:.2f} ms)"
        if rank == 0:
            print(line, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

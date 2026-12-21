"""Download the first shards of the public, pre-tokenized DCLM stream and make them readable by Megatron.

    python clusterbot/prepare_dclm.py <out dir> <config.yaml> [Megatron args that override the config]

Dataset: a9lim/dclm-100b-neox (ODC-By), DCLM-100B tokenized with GPT-NeoX-20B (EOD 0) into one contiguous uint32
token stream: train.NNNN.bin shards of 2^28 tokens, plus val.bin (a held-out 100M-token slice). Pinned to one
revision so every ClusterBot run sees the same data.

Each shard gets a Megatron .idx that describes it as ONE sequence of int32 tokens (the ids are < 2^31, so the uint32
bytes read unchanged). Megatron then cuts the stream into consecutive samples and shuffles the samples; the
source is already shuffled at the document level, so no document boundaries are needed.

Downloads ceil(train tokens / 2^28) + 1 shards (train tokens = train_iters x global_batch_size x seq_length),
with the job's HF_TOKEN (the user's account; user 2026-12-21, after HF warned that the cluster IP's anonymous
downloads were near their quota); without one, anonymously. Writes <out dir>/train_paths.txt last, with the
--train-data-path value (equal weights); its presence marks the data as ready.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import yaml
from huggingface_hub import snapshot_download

from megatron.core.datasets.indexed_dataset import _IndexWriter

REPO = "a9lim/dclm-100b-neox"
REVISION = "7466faff94e5a9c3ecff6fb986e69e36a244dfa3"
SHARD_TOKENS = 2**28


def main():
    out, config, overrides = sys.argv[1], sys.argv[2], sys.argv[3:]
    with open(config) as f:
        cfg = yaml.safe_load(f)
    p = argparse.ArgumentParser()
    for k in ("train_iters", "global_batch_size", "seq_length"):
        p.add_argument("--" + k.replace("_", "-"), dest=k, type=int, default=cfg[k])
    a, _ = p.parse_known_args(overrides)

    train_tokens = a.train_iters * a.global_batch_size * a.seq_length
    n_shards = math.ceil(train_tokens / SHARD_TOKENS) + 1
    names = [f"train.{i:04d}.bin" for i in range(n_shards)] + ["val.bin"]
    print(f"[prepare_dclm] {train_tokens / 1e9:.2f}B train tokens -> {n_shards} shards of 2^28, plus val.bin")

    t0 = time.time()
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=out, allow_patterns=names,
                      max_workers=8)
    gib = sum(os.path.getsize(os.path.join(out, n)) for n in names) / 2**30
    print(f"[prepare_dclm] downloaded {gib:.1f} GiB in {time.time() - t0:.0f} s")

    for n in names:
        prefix = os.path.join(out, n[: -len(".bin")])
        with _IndexWriter(prefix + ".idx", np.int32) as w:
            w.write([os.path.getsize(prefix + ".bin") // 4], None, [0, 1])

    train = " ".join(f"1 {os.path.join(out, n[: -len('.bin')])}" for n in names[:-1])
    with open(os.path.join(out, "train_paths.txt.tmp"), "w") as f:
        f.write(train + "\n")
    os.replace(os.path.join(out, "train_paths.txt.tmp"), os.path.join(out, "train_paths.txt"))


if __name__ == "__main__":
    main()

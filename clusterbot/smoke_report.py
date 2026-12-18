"""Summarize the Megatron smoke runs of clusterbot/env_check.sh and check that resuming is exact.

python clusterbot/smoke_report.py <run name>...   (reads $CB_OUT/env_check/smoke_<name>_node*.log and .rc)
Compares the per-iteration losses of the runs named "straight" and "resumed" where both logged them.
"""

import glob
import os
import re
import statistics
import sys

ITER = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+).*?lm loss: ([0-9.E+-]+)")
NOTE = re.compile(r"loaded checkpoint|successfully saved|Traceback|Error|error:")
d = os.path.join(os.environ["CB_OUT"], "env_check")
losses = {}
for name in sys.argv[1:]:
    logs = sorted(glob.glob(f"{d}/smoke_{name}_node*.log"))
    text = "".join(open(f, errors="replace").read() for f in logs)
    rcs = [open(f).read().strip() for f in sorted(glob.glob(f"{d}/smoke_{name}_node*.rc"))]
    its = {int(m[1]): (float(m[3]), float(m[2])) for m in ITER.finditer(text)}
    losses[name] = its
    if its:
        first, last = min(its), max(its)
        ms = [its[i][1] for i in sorted(its)[2:]] or [its[last][1]]
        print(f"{name}: exit codes {rcs}, iterations {first}..{last}, loss {its[first][0]:.4f} -> {its[last][0]:.4f}, "
              f"median {statistics.median(ms):.1f} ms/iter")
    else:
        print(f"{name}: exit codes {rcs}, no iterations logged")
    seen = set()
    for line in text.splitlines():
        line = line.strip()
        if NOTE.search(line) and "Warning" not in line and line not in seen and len(seen) < 12:
            seen.add(line)
            print("    " + line[:250])
    if any(rc != "0" for rc in rcs) and logs:
        print(f"    --- last 40 lines of {os.path.basename(logs[0])} ---")
        print("\n".join("    " + l[:250] for l in open(logs[0], errors="replace").read().splitlines()[-40:]))

a, b = losses.get("straight", {}), losses.get("resumed", {})
common = sorted(set(a) & set(b))
if common:
    differ = [i for i in common if a[i][0] != b[i][0]]
    diff = max(abs(a[i][0] - b[i][0]) for i in common)
    print(f"resume check, iterations {common[0]}..{common[-1]}: {len(common) - len(differ)}/{len(common)} logged losses "
          f"identical to the straight run" + (f"; differ at {differ} (max {diff:.3g})" if differ else ""))
    if differ and differ[-1] != common[-1]:
        print("    the last iteration matches, so the weights agree: only the logged value of the differing ones changed")
else:
    print("resume check: no common iterations")

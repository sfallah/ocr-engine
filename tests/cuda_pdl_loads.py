"""No kernel reads the output of the one before ahead of its pdl_wait().

    python tests/cuda_pdl_loads.py path/to/cuobjdump path/to/binary

ptxas may move an ld.global.nc load (__ldg, or through a const __restrict__ pointer) in front of griddepcontrol.wait.
Only the machine code shows it, so this counts those loads (LDG ... CONSTANT) ahead of the last wait (ACQBULK) of every
kernel that has one, in the order of the listing. Exit code 77: no such kernel, the build is for GPUs before sm_90.
"""
import re
import subprocess
import sys

# reads nothing but weights before it waits, on purpose
ALLOWED = {"k_router": 16}

sass = subprocess.run([sys.argv[1], "-sass", sys.argv[2]], capture_output=True, text=True, check=True).stdout
kernels = waiting = failed = 0
for text in re.split(r"Function : ", sass)[1:]:
    name = text.split()[0]
    code = re.findall(r"/\*[0-9a-f]{4,}\*/\s+(.*?);", text)
    kernels += 1
    waits = [i for i, c in enumerate(code) if "ACQBULK" in c]
    if not waits:
        continue
    waiting += 1
    early = [c for c in code[:waits[-1]] if re.search(r"\bLDG\S*\.CONSTANT", c)]
    allowed = next((n for k, n in ALLOWED.items() if f"{len(k)}{k}" in name), 0)
    if len(early) > allowed:
        failed += 1
        print(f"{name}: {len(early)} loads before the wait, {allowed} allowed, the first: {early[0]}")

print(f"cuda_pdl_loads: {kernels} kernels, {waiting} wait, {failed} failed")
if not kernels:
    sys.exit("no kernels in the listing")
sys.exit(1 if failed else 0 if waiting else 77)

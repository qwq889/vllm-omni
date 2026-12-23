from pathlib import Path
import hashlib,json,re,subprocess,sys

root = Path(__file__).resolve().parent
def read(name):
    return (root / name).read_text(encoding="utf8")

def check(ok, label):
    if not ok:
        raise ValueError(label)

source = json.loads(read("source.json"))
check(source["commit"] == "573ece2932d7ecb35809d93aabdbf3f536552ceb", "revision")
if len(sys.argv) == 2:
    for name, digest in source["sha256"].items():
        blob = subprocess.check_output(["git", "-C", sys.argv[1], "show", source["commit"] + ":" + name])
        check(hashlib.sha256(blob).hexdigest() == digest, name)
check("46 passed" in read("dec23-combined.log"), "guard tests")
check(sorted(read("dec23-gloo.log").splitlines()) ==
      sorted(f"{rank} {dp} PASS" for rank in range(4) for dp in (4, 2)), "Gloo agreement")
pc = read("dec23-pc.log")
check(pc.count("Passed") == 21 and pc.count("Skipped") == 8 and "Failed" not in pc, "hooks")
test = read("test.log")
for op in ("pre_matches_eager", "post_matches_native"):
    check("test_real_npu_mhc_" + op in test, op)
metrics = read("metrics.log")
check(all("2 passed" in log for log in (test, metrics)), "pytest")
rows = re.findall(r"MEASURE test_real_npu_mhc_(\w+) npu:0 torch\.(\w+) (\([^)]*\)) (\{.*?\}) abs_max (\S+) mae (\S+) violations (\d+)",metrics)
check(len(rows) == 4, "output count")
for (op,dtype,shape,tolerance,peak,mae,n), ref in zip(rows,json.loads(read("outputs.json")),strict=True):
    check([op,dtype,shape,tolerance,float(peak),float(mae),int(n)] == ref and int(n)==0, shape)
print("Verified recorded PRE/POST metrics, guards, startup votes and hooks.")

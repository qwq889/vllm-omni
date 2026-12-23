"""Check pinned Git objects without checking out or importing model code."""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "e1c5075cbbf32192826a143fb716166df988c593"
HEAD = "573ece2932d7ecb35809d93aabdbf3f536552ceb"
ROOT = "vllm_omni/diffusion/models/magi2/"
MHC, PIPE = ROOT + "layers/npu/mhc.py", ROOT + "pipeline_magi2.py"
REPO = sys.argv[1]


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args])


def check(value, label):
    if not value:
        raise SystemExit("Mismatch: " + label)


def functions(tree):
    owners = [tree] + [n for n in tree.body if isinstance(n, ast.ClassDef)]
    return {getattr(o, "name", "module") + "." + n.name: n
            for o in owners for n in o.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def compare(path):
    trees = [ast.parse(git("show", rev + ":" + path)) for rev in (BASE, HEAD)]
    old, new = map(functions, trees)
    check(old.keys() == new.keys(), path)
    changes = sorted(k for k in old if ast.dump(old[k]) != ast.dump(new[k]))
    check(changes == (["Magi2Pipeline.__init__", "module._npu_options"] if path == PIPE else []), path)
    if path == PIPE:
        init = new["Magi2Pipeline.__init__"]
        startup = next(n for n in init.body if isinstance(n, ast.Assign)
                       and ast.unparse(n.targets[0]) == "startup_group")
        check(ast.unparse(startup.value) == "get_magi2_replica_group(1) if mmap_dlo else self._parallel_group",
              "resident startup group")
        check([ast.unparse(n.value) for n in ast.walk(init)
               if isinstance(n, ast.keyword) and n.arg == "sinkhorn_group"] == ["self._parallel_group"],
              "sampler group")
        guards = {ast.unparse(n.test) for n in new["module._npu_options"].body if isinstance(n, ast.If)}
        for option in ("mhc_pre", "sinkhorn"):
            check(f"mmap_dlo and flags['{option}'] == 1" in guards, option)
    # Restore just these two definitions to check the entire remaining module AST.
    if path == PIPE:
        for owner in [trees[1]] + [n for n in trees[1].body if isinstance(n, ast.ClassDef)]:
            for i, node in enumerate(owner.body):
                name = getattr(owner, "name", "module") + "." + getattr(node, "name", "")
                if name in changes:
                    owner.body[i] = old[name]
    check(ast.dump(trees[0]) == ast.dump(trees[1]), "remaining module AST")
    return dict(functions=len(old), changed=changes, remaining_module_ast_equal=True)


files = git("diff", "--no-renames", "--name-only", BASE, HEAD).decode().splitlines()
check(set(files) == {MHC, PIPE, "recipes/SandAI/MAGI-2-preview-NPU.md",
                     "tests/diffusion/models/magi2/test_npu_layers.py",
                     "tests/diffusion/models/magi2/test_mhc_fast_path_guards.py"}, "changed files")
patch = git("diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv",
            "--no-renames", "--no-color", "--diff-algorithm=myers", "--indent-heuristic",
            "--src-prefix=a/", "--dst-prefix=b/", "-U3", BASE, HEAD)
report = dict(benchmark=BASE, compared_head=HEAD, files=files,
              patch_sha256=hashlib.sha256(patch).hexdigest(),
              production={p: compare(p) for p in (MHC, PIPE)})
check(sum(x["functions"] for x in report["production"].values()) == 52, "function count")
check(patch == (HERE / "changes.diff").read_bytes().replace(b"\r\n", b"\n"), "Git diff")
check(report == json.loads((HERE / "result.json").read_text()), "report")
print(json.dumps(report, indent=2))

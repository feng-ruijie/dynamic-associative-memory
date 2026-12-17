"""Build the local wheel in isolation and verify it without importing this checkout."""
from __future__ import annotations

import ast
from importlib.util import resolve_name
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from .common import ROOT, RUN, CORE, files, now, sha, save
from agentos_memory import VERSION
from agentos_memory.demo import page
from agentos_memory.scenes import cases

APP = ROOT / "agentos_memory"
OUT = ROOT / "output/v1"
TEST = RUN / "interface"
TOML = """
[build-system]
requires = ["setuptools>=70", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "agentos-memory"
version = "VERSION"
description = "Local associative memory for agent task resumption"
requires-python = ">=3.11"
dependencies = ["numpy>=1.24"]

[project.scripts]
agentos-memory = "agentos_memory.__main__:main"

[tool.setuptools.packages.find]
include = ["agentos_memory*"]
namespaces = false

[tool.setuptools.package-data]
agentos_memory = ["configs/*.json", "ui/*.css", "ui/*.html", "ui/*.js"]
""".replace("VERSION",VERSION)


def sources():
    """Make all transitive relative imports private to the wheel."""
    pending = ["associative_memory.v1." + path.stem for path in CORE.glob("*.py")]
    visited = set()
    while pending:
        mod = pending.pop()
        if mod in visited:
            continue
        visited.add(mod)
        relative = Path(*mod.split(".")).with_suffix(".py")
        assert relative.parts[0] == "associative_memory"
        yield relative
        for child in ast.walk(ast.parse((ROOT / relative).read_text("utf-8"))):
            if isinstance(child, ast.ImportFrom) and child.level:
                base = resolve_name("." * child.level + (child.module or ""), mod.rpartition(".")[0])
                pending.extend([base] if child.module else [base + "." + n.name for n in child.names])
    yield Path("associative_memory/__init__.py")
    for name in ("companion-memory", "return-context", "session-return"):
        yield Path("configs") / (name + ".json")


def run():
    start = perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    TEST.mkdir(exist_ok=True, parents=True)
    names = [*APP.glob("*.py"), *(APP / "ui").glob("*")]
    frozen = [ROOT / path for path in sources()]
    wheel = OUT / f"agentos_memory-{VERSION}-py3-none-any.whl"
    demo = OUT / "agent-memory.html"
    for _, response in cases():
        assert response and ("plans" in response or "files" in response)
    demo.write_bytes(page(offline=True))
    instructions = (APP / "README.md").read_text("utf-8")
    example = instructions.split("~~~python\n".replace("~",chr(96)),1)[1].split(chr(96)*3,1)[0]
    python = sys.executable
    logs = []
    with TemporaryDirectory() as tmp:
        stage = Path(tmp) / "build"
        local = Path(tmp) / "installed"
        for path in names + frozen:
            relative = path.relative_to(APP if path in names else ROOT)
            copy = stage / "agentos_memory" / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
        (stage / "pyproject.toml").write_text(TOML, encoding="utf-8", newline="\n")

        def invoke(command):
            result = subprocess.run([python,"-I","-B",*command],cwd=stage,encoding="utf-8",errors="replace",
                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                      env={**os.environ, "SOURCE_DATE_EPOCH":"1767225600", "PIP_NO_INDEX":"1",
                           "PIP_DISABLE_PIP_VERSION_CHECK":"1"})
            logs.append(result.stdout)
            if result.returncode:
                print(result.stdout[-2400:])
                raise RuntimeError("Isolated package check failed")
            return result.stdout

        invoke(["-m","pip","wheel","--no-index","--no-build-isolation","--no-deps","-w",tmp,"."])
        package = Path(tmp) / wheel.name
        with ZipFile(package) as archive:
            assert archive.testzip() is None
            assert all(f.startswith(("agentos_memory/","agentos_memory-")) for f in archive.namelist())
            for path in frozen:
                assert archive.read("agentos_memory/"+path.relative_to(ROOT).as_posix()) == path.read_bytes()
        invoke(["-m","pip","install","--no-index","--no-deps","--no-compile","--target",str(local),str(package)])
        smoke = """
import sys, json, pathlib
sys.path.insert(0,sys.argv[1])
import agentos_memory as am
from agentos_memory.demo import page
from agentos_memory.scenes import replay, Demo
assert pathlib.Path(am.__file__).resolve().is_relative_to(sys.argv[1])
assert am.core.__name__ == 'agentos_memory.associative_memory.v1'
assert page(offline=True)==pathlib.Path(sys.argv[2]).read_bytes()
assert replay(Demo('file',1))['files']['method']=='new'
with am.AgentMemory(':memory:', 'u', completion_feed=False) as m:
    assert m.forecast_activity(am.Request('demo',2,channel='ui')).method=='full'
""" + example + """
print(json.dumps(dict(version=am.VERSION,python=sys.version.split()[0],wheel_only=True),ensure_ascii=True))
"""
        check = json.loads(invoke(["-c",smoke,str(local),str(demo)]).strip().splitlines()[-1])
        shutil.copyfile(package,wheel)
    (TEST / "wheel.log").write_text("\n".join(logs),encoding="utf-8")
    result = dict(done=now(),seconds=perf_counter()-start,check=check,
                  variants=sum(1 for _ in cases()),output=files([demo,wheel]),
                  source=files([*names,*frozen,APP/"README.md",Path(__file__)]))
    (TEST / "wheel.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(check,wheel.name,sha(wheel),result["variants"])


if __name__ == "__main__":
    assert __debug__
    run()

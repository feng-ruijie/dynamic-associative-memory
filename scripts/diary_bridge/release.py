"""Build a new distribution; leave the frozen V1 wheel and research modules intact."""
from __future__ import annotations
import io,json,os,shutil,subprocess,sys,unittest,zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.v1_study import package
from scripts.v1_study.common import ROOT,files,sha,receipt,now,read
from .prepare import OUT,validate,PARSER

DEST=ROOT/"output/diary-bridge"
VERSION="1.0.1"
WHEEL=f"agentos_memory-{VERSION}-py3-none-any.whl"
LIB=ROOT/"agentos_memory"


def tests():
    started=perf_counter()
    suites=unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    path=OUT/"tests.log"
    with path.open("w",encoding="utf8") as f:
        results=unittest.TextTestRunner(stream=f,verbosity=2).run(suites)
    record=dict(done=now(),seconds=perf_counter()-started,ran=results.testsRun,skipped=len(results.skipped),
                failed=len(results.failures),errors=len(results.errors),passed=results.testsRun-len(results.skipped)
                -len(results.failures)-len(results.errors)-len(results.expectedFailures)-len(results.unexpectedSuccesses),
                log=sha(path))
    print(record)
    assert results.wasSuccessful()
    (OUT/"tests.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")


def build():
    t=perf_counter()
    validate()
    DEST.mkdir(parents=True,exist_ok=True)
    dist=DEST/WHEEL
    logs=[]
    env=dict(os.environ,PIP_NO_INDEX="1",SOURCE_DATE_EPOCH="1767225600",PIP_DISABLE_PIP_VERSION_CHECK="1")
    with TemporaryDirectory() as tmp:
        base=Path(tmp)
        working=base/"build"
        installed=base/"isolated"
        sources=[*(ROOT/p for p in package.sources()),*LIB.glob("*.py"),*(LIB/"ui").glob("*")]
        for path in sources:
            dest=working/"agentos_memory"/path.relative_to(LIB if path.is_relative_to(LIB) else ROOT)
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(path,dest)
        init=working/"agentos_memory/__init__.py"
        setup=init.read_text(encoding="utf8")
        assert "VERSION = __version__ = core.VERSION" in setup
        init.write_text(setup.replace("VERSION = __version__ = core.VERSION",f'VERSION = __version__ = "{VERSION}"'),encoding="utf8",newline="\n")
        toml=package.TOML.replace(f'version = "{package.VERSION}"',f'version = "{VERSION}"').replace(
            "[project.scripts]",'[project.scripts]\nagentos-import = "agentos_memory.import_log:main"')
        (working/"pyproject.toml").write_text(toml,encoding="utf8")
        def invoke(args):
            p=subprocess.run([sys.executable,"-I","-B",*args],cwd=working,env=env,stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,encoding="utf8",errors="replace")
            logs.append(p.stdout)
            if p.returncode:
                raise RuntimeError(p.stdout[-1400:])
            return p.stdout
        invoke(["-m","pip","wheel","--no-deps","--no-index","--no-build-isolation","-w",str(base),"."])
        with zipfile.ZipFile(base/WHEEL) as contents:
            assert contents.testzip() is None
            assert contents.read("agentos_memory/diary.py")==PARSER.read_bytes()
        invoke(["-m","pip","install","--no-compile","--no-index","--no-deps","--target",str(installed),str(base/WHEEL)])
        test=invoke(["-c",r'''
import sys,pathlib,json,io,contextlib
sys.path.insert(0,sys.argv[1])
import agentos_memory as am
from agentos_memory.import_log import main
assert am.__version__=="1.0.1"
assert pathlib.Path(am.__file__).is_relative_to(sys.argv[1])
assert am.core.VERSION=="1.0.0"
log=pathlib.Path("event.jsonl")
log.write_text(json.dumps(dict(time=1,content='登记任务 job 模型测试 bench {"model":"4B","workers":3}\n已采纳 评测台 [日常] → job\n评测台 job 今后固定使用它。'))+"\n",encoding="utf8")
def submit(extra):
    sys.argv=["agentos-import","--db","run.db","--owner","a","--project","p",*extra,str(log)]
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    return json.loads(buf.getvalue())
staged=submit(["--prompts"])
ident,=staged["questions"]
assert staged["inserted"]==0
answer=pathlib.Path("answer.jsonl")
answer.write_text(json.dumps(dict(id=ident,text="L",finished=True))+"\n",encoding="utf8")
response=submit(["--receipts",str(answer)])
assert response["inserted"]==3 and not response["needs_review"]
assert submit(["--receipts",str(answer)])["inserted"]==0
with am.AgentMemory("run.db","a") as m:
    q=am.Request("p",5000,"再来一次",view="评测台")
    assert m.suggest(q).plan["arguments"]=={"model":"4B","workers":3}
    assert len(m.history("p"))==3
print(json.dumps({"installed":am.VERSION,"engine":am.core.VERSION,"cli":response,"duplicate_inserted":0}))
''',str(installed)])
        check=json.loads(test)
        shutil.copyfile(base/WHEEL,dist)
    (OUT/"wheel.log").write_text("\n".join(logs),encoding="utf8")
    record=dict(done=now(),seconds=perf_counter()-t,smoke=check,source=files([*sources,Path(__file__)]),
                 wheel=sha(dist),log=sha(OUT/"wheel.log"))
    (OUT/"wheel.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(check,sha(dist))


if __name__=="__main__":
    assert __debug__
    (tests if "--tests" in sys.argv else build)()

"""Opt-in, process-scoped Python evaluation inside a disposable local container."""
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import subprocess
import sys
import threading

IMAGE = "python@sha256:2dafa4c95926379dcc636436837cce19e084c7c42cf65f141e011529febca06e"
WARNING = """Generated code can be destructive or deceptive. Only run tasks you are authorized to test. Inspect the prompts, generated files and tests. This mode runs generated Python in local disposable Linux containers with no network or host mounts. Isolation reduces risk but cannot guarantee safety. The surrounding research programs and model runtimes still run on your computer. Never use secrets or sensitive data. This unlock applies only to this process."""
_session = None
_lock = threading.Lock()

def authorize():
    global _session
    from workshop_core.terms import require_agreement
    require_agreement()
    with _lock:
        if _session == os.getpid():
            return
        print("\nAdvanced execution is locked\n" + WARNING, file=sys.stderr)
        if not sys.stdin or not sys.stdin.isatty() or input("Type UNLOCK to accept these risks for this process > ").strip() != "UNLOCK":
            raise SystemExit("Advanced execution stays locked.")
        _session = os.getpid()

def safe_path(root, rel):
    parts = rel.split("/")
    if not parts or any(not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p) or p.endswith(".") for p in parts):
        raise ValueError("Invalid generated project path")
    p = Path(root).resolve(strict=True)
    for part in parts:
        p = p / part
        if p.is_symlink() or (p.exists() and getattr(p.lstat(), "st_file_attributes", 0) & 1024):
            raise ValueError("Refusing linked files")
    return p

_BOOT = """import json,sys,pathlib,os
job=json.load(sys.stdin)
for rel,txt in job['files'].items():
    p=pathlib.Path('/job')/rel
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',encoding='utf8') as f:f.write(txt)
sys.path.insert(0,'/job')
exec(compile(job['code'],'<experiment>','exec'),{'__name__':'__main__','__file__':'/job/example.py'})
"""

def evaluate(code, *, cwd=None, timeout=6):
    authorize()
    if not isinstance(code,str) or len(code)>1048576:
        raise ValueError("Limit program text to 1 MiB")
    files = {}
    if cwd is not None:
        root = Path(cwd).resolve(strict=True)
        size = 0
        for f in root.rglob("*"):
            rel = f.relative_to(root).as_posix()
            if f != safe_path(root, rel):
                raise ValueError("Invalid project name")
            if f.is_dir():
                continue
            if not f.is_file() or f.stat().st_nlink!=1:
                raise ValueError("Only new regular files are accepted")
            size += f.stat().st_size
            if size > 4 << 20 or len(files)>=256:
                raise ValueError("Generated project too large")
            files[rel] = f.read_text(encoding="utf8")
    payload = json.dumps(dict(files=files,code=code)).encode()
    exe = shutil.which("docker")
    if not exe:
        raise SystemExit("Docker required. Host execution is disabled.")
    name = "nw-check-" + secrets.token_hex(12)
    endpoint = "npipe:////./pipe/dockerDesktopLinuxEngine" if os.name=="nt" else "unix:///var/run/docker.sock"
    docker = [exe, "--host",endpoint]
    cmd = docker + ["run","--rm","-i","--name",name,"--pull=never","--network=none",
           "--read-only","--cap-drop=ALL","--security-opt=no-new-privileges",
           "--pids-limit=32","--memory=256m","--memory-swap=256m","--cpus=1",
           "--log-driver=none","--user=65534:65534","--tmpfs=/job:rw,noexec,nosuid,nodev,size=16m,mode=1777",
           "--workdir=/job",IMAGE,"python","-I","-B","-c",_BOOT]
    env={k:v for k,v in os.environ.items()if k.upper() in ("SYSTEMROOT","WINDIR","PATH","HOME","USERPROFILE","TMP","TEMP","PROGRAMDATA","APPDATA")}
    proc=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    limit=131072
    def drain(pipe, data):
        with pipe:
            while part:=pipe.read(8192):
                if len(data)<limit:
                    data.extend(part[:limit-len(data)])
    out,err=bytearray(),bytearray()
    def feed():
        try:
            with proc.stdin:
                proc.stdin.write(payload)
        except OSError:
            pass
    threads=[threading.Thread(target=fn,args=args,daemon=True)for fn,args in [(feed,()),(drain,(proc.stdout,out)),(drain,(proc.stderr,err))]]
    for thread in threads:
        thread.start()
    try:
        proc.wait(timeout=min(60,max(1,float(timeout)))+3)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
            subprocess.run(docker+["rm","-f",name],env=env,timeout=10,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for thread in threads:
            thread.join(timeout=2)
    if proc.returncode in (125,126,127):
        raise SystemExit("Local container unavailable. Start Docker and install the pinned Python image. No host fallback.")
    return subprocess.CompletedProcess(["isolated-python"],proc.returncode,out.decode("utf-8","replace"),err.decode("utf-8","replace"))


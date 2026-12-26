"""Record what produced a benchmark report so a resumed or quoted run can be traced.

The record sits next to the report as ``<name>.meta.json``. It holds SHA-256
digests of the project modules the process imported, the model and data files,
the simulator sources and tables, plus package versions and run settings.
"""
from __future__ import annotations
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from app import ROOT

PACKAGES=('numpy','onnxruntime','jpype1','gymnasium','pettingzoo','crforge-env','towerbench')
# Fields that must match before a run may continue in an existing report.
STABLE=('settings','code','inputs','packages','python','java','machine')
# Finder metadata and bytecode never affect a run.
SKIP_NAMES={'.DS_Store'}

def digest(path:Path)->str:
    """SHA-256 of a file, or of a directory's sorted relative paths, executable bits and file digests."""
    path=Path(path)
    if path.is_dir():
        h=hashlib.sha256()
        files=sorted(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                     and p.suffix!='.pyc' and p.name not in SKIP_NAMES)
        for f in files:
            mode=b'x' if os.stat(f).st_mode&0o111 else b'-'
            h.update(f.relative_to(path).as_posix().encode()+b'\0'+mode+digest(f).encode()+b'\n')
        return h.hexdigest()
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def label(path:Path)->str:
    try:return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:return str(path)

def code()->dict[str,str]:
    """Project source files imported by this process, outside the virtualenv and caches."""
    files=set()
    for module in list(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if not name:continue
        p=Path(name).resolve()
        if p.suffix=='.py' and ROOT in p.parents and not {'.venv','.cache'}&set(p.relative_to(ROOT).parts):
            files.add(p)
    return {label(p):digest(p) for p in sorted(files)}

def git(repo:Path=ROOT,exclude:tuple[str,...]=())->dict:
    """HEAD and whether tracked files differ from it, ignoring the given paths (such as report outputs)."""
    def run(*args):
        r=subprocess.run(['git','-C',str(repo),*args],capture_output=True,text=True)
        return r.stdout.strip() if r.returncode==0 else None
    status=run('status','--porcelain','--untracked-files=no','--','.',*(f':(exclude){p}' for p in exclude))
    return dict(commit=run('rev-parse','HEAD'),dirty=None if status is None else bool(status))

def packages()->dict[str,str|None]:
    out={}
    for name in PACKAGES:
        try:out[name]=md.version(name)
        except md.PackageNotFoundError:out[name]=None
    return out

def java()->str|None:
    home=os.environ.get('JAVA_HOME')
    release=Path(home)/'release' if home else None
    if not release or not release.is_file():return None
    for line in release.read_text().splitlines():
        if line.startswith('JAVA_RUNTIME_VERSION='):return line.split('=',1)[1].strip('"')
    return None

def now()->str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')

def snapshot(settings:dict,inputs:dict[str,Path],sources:dict[str,Path]|None=None,exclude:tuple[str,...]=())->dict:
    hashed={}
    for k,v in sorted(inputs.items()):
        if not Path(v).exists():raise FileNotFoundError(f'Missing input {k}: {v}')
        hashed[k]=digest(v)
    return dict(settings=settings,code=code(),inputs=hashed,
        packages=packages(),python=platform.python_version(),java=java(),
        sources={k:git(v)['commit'] for k,v in (sources or {}).items()},
        git=git(exclude=exclude),machine=platform.machine(),system=platform.mac_ver()[0] or platform.platform())

def differences(old:dict,new:dict)->list[str]:
    """Names of stable fields that differ, with the first differing keys for dicts.

    For ``code``, a file in the new record must match the old digest. A file only in the old
    record (imported lazily by the earlier process) must still match on disk.
    """
    out=[]
    for field in STABLE:
        a,b=old.get(field),new.get(field)
        if a==b:continue
        if isinstance(a,dict) and isinstance(b,dict):
            if field=='code':
                keys=[k for k in b if a.get(k)!=b[k]]
                keys+=[k for k in a if k not in b and not ((ROOT/k).is_file() and digest(ROOT/k)==a[k])]
                keys=sorted(keys)
            else:keys=sorted(k for k in a.keys()|b.keys() if a.get(k)!=b.get(k))
            if not keys:continue
            out.append(field+': '+', '.join(keys[:4])+(' …' if len(keys)>4 else ''))
        else:out.append(field)
    return out

def path_for(report:Path)->Path:
    report=Path(report)
    return report.with_suffix('.meta.json') if report.suffix=='.json' else report.with_name(report.name+'.meta.json')

def write(report:Path,meta:dict):
    target=path_for(report)
    tmp=target.with_name(target.name+'.tmp')
    tmp.write_text(json.dumps(meta,indent=1,sort_keys=True)+'\n')
    tmp.replace(target)

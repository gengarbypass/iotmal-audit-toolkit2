"""Run inside WSL2 Ubuntu. Trace only allowlisted, locally package-verified benign ELF workloads."""
import argparse
import csv
import datetime
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from workloads import cases

HERE=Path(__file__).resolve().parent
TOOLS={"strace.deb":"aa530bb652e46beaf92d5c916403182a5ac6b2ba79a94f18e5b9da45d1799ee5",
       "libunwind.deb":"7a9978fadf0940f45500ced0fba219cb5954f322a31068b7b32ad04f3ddc5c3f"}
PATH="/usr/bin:/bin:/usr/sbin:/sbin"
REPEATS=3
ENTRY=re.compile(r"^\s*(\d+)\s+\d+\.\d+\s+([A-Za-z_][A-Za-z_0-9]*)\(")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def discover():
    items=[]; targets={}
    for category,name,*args in cases():
        found=shutil.which(name,path=PATH)
        row=dict(category=category,name=name,args=json.dumps(args),executable=found or "",
                 realpath="",package="",version="",md5="",sha256="",eligibility="",alias_of="")
        if found:
            target=Path(found).resolve()
            data=target.read_bytes()
            row.update(realpath=str(target),md5=hashlib.md5(data).hexdigest(),sha256=hashlib.sha256(data).hexdigest())
            if not (data[:6]==b"\x7fELF\x02\x01" and int.from_bytes(data[18:20],"little")==62):
                row["eligibility"]="not_x86_64_ELF"
            else:
                targets.setdefault(str(target).lstrip("/"),[]).append(row)
        else:
            row["eligibility"]="unavailable"
        items.append(row)
    for f in sorted(Path("/var/lib/dpkg/info").glob("*.md5sums")):
        for line in f.read_text(errors="replace").splitlines():
            entry=line.split(None,1)
            if len(entry)!=2: continue
            h,rel=entry
            for row in targets.get(rel,[]):
                if h==row["md5"]:
                    row["package"]=f.name.removesuffix(".md5sums")
    versions={}
    chosen={}
    for row in items:
        if row["eligibility"]: continue
        pkg=row["package"]
        if not pkg:
            row["eligibility"]="no_matching_dpkg_digest"
            continue
        if pkg not in versions:
            versions[pkg]=subprocess.check_output(["dpkg-query","-W","-f=${Version}",pkg],text=True)
        row["version"]=versions[pkg]
        h=row["sha256"]
        if h in chosen:
            row.update(eligibility="same_ELF_as_prior_case",alias_of=chosen[h])
        else:
            row["eligibility"]="selected"
            chosen[h]=row["name"]
    return items


def fixtures(work):
    sample="".join(f"alpha,{n:04d},green\nbeta,{n:04d},blue\n" for n in range(96))
    for filename,text in {"data.txt":sample,"second.txt":sample,"sorted.txt":"a one\nb two\nc three\n",
                          "tabs.txt":"a\tb\tc\n","graph.txt":"a b\nb c\n","macro.m4":"define(`A',`hello')A\n",
                          "Makefile":"$(info benign)\nall:\n\t@:\n","fixture.json":'{"n":42}\n',
                          "fixture.roff":".TH BENIGN 1\n.SH NAME\nbenign\n","fixture.s":".text\n"}.items():
        (work/filename).write_text(text,encoding="utf8")
    data=sample.encode()
    with tarfile.open(work/"fixture.tar","w") as tar:
        info=tarfile.TarInfo("data.txt");info.size=len(data)
        tar.addfile(info,io.BytesIO(data))
    with zipfile.ZipFile(work/"fixture.zip","w") as archive:
        archive.writestr(zipfile.ZipInfo("data.txt",date_time=(2020,1,1,0,0,0)),data)


def parse_log(path):
    names=[]; pids={}; unhandled=[]; resumed=0; unfinished=0
    for line in path.read_text(errors="replace").splitlines():
        m=ENTRY.match(line)
        if m:
            pid,name=m.groups()
            names.append((pids.setdefault(pid,len(pids)+1),name))
            unfinished+=int("<unfinished ...>" in line)
        elif re.search(r"<\.\.\. [A-Za-z_][\w]* resumed>",line):
            resumed+=1
        elif re.search(r"\s(?:--- SIG|\+\+\+ (?:exited|killed|superseded))",line):
            continue
        else:
            unhandled.append(line[:160])
    return names,unfinished,resumed,unhandled


def collect(packages,output):
    if "microsoft" not in platform.release().lower() or platform.machine()!="x86_64" or os.getuid()==0:
        raise ValueError("Use unprivileged WSL2 x86_64 Ubuntu")
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="iotmal-benign-") as temp:
        base=Path(temp)
        toolroot=base/"tool"
        toolroot.mkdir()
        for name,h in TOOLS.items():
            p=packages/name
            if digest(p)!=h: raise ValueError("Tool package hash mismatch: "+name)
            subprocess.run(["dpkg-deb","-x",str(p),str(toolroot)],check=True)
        launcher=["/lib64/ld-linux-x86-64.so.2","--library-path",str(toolroot/"usr/lib/x86_64-linux-gnu"),
                  str(toolroot/"usr/bin/strace")]
        tracer_version=subprocess.check_output([*launcher,"-V"],text=True).splitlines()[0]
        manifest=discover()
        write_csv(output/"候选程序与包校验.csv",manifest)
        selected=[r for r in manifest if r["eligibility"]=="selected"]
        protocol=dict(utc_before_collection=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      frozen_model_sha256=digest(HERE/"frozen_model.joblib"),
                      workload_sha256=digest(HERE/"workloads.py"),collector_sha256=digest(Path(__file__)),
                      platform=platform.platform(),ubuntu=platform.freedesktop_os_release()["PRETTY_NAME"],
                      tracer=tracer_version,tool_sha256=TOOLS,input_scope="controlled benign distro ELF, no dataset executables",
                      selection="fixed ordered allowlist, package MD5 verification and x86-64 native ELF; first name per SHA256",
                      fixed_model="reconstructed historical STRACE-only RF; attack strictly when score > 0.5",
                      primary="first successful-design run (repeat 1 must have return code 0, a complete nonempty parse); never substitute later repeats",
                      repeats=REPEATS,unit="one unique executable SHA256",projection="exact frozen 181 names, all event positions retained, rolling 20; three prespecified sensitivity variants",
                      workload_scope="synthetic fixtures and local system queries; selected installed system tools, convenience sample; sequential single host",
                      ci="two-sided 95% Wilson for descriptive program proportion; does not represent random device sampling",
                      n_candidates=len(manifest),n_selected=len(selected))
        (output/"collection_protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf8")
        logs=[]
        with gzip.open(output/"ordered_events.tsv.gz","wt",encoding="utf8",newline="") as stream:
            events=csv.writer(stream,delimiter="\t",lineterminator="\n")
            events.writerow(["sha256","repeat","event","process","syscall"])
            for repeat in range(1,REPEATS+1):
                for row in selected:
                    if digest(Path(row["realpath"]))!=row["sha256"]: raise RuntimeError("Executable changed during experiment")
                    with tempfile.TemporaryDirectory(dir=base) as local:
                        work=Path(local)
                        fixtures(work)
                        raw=base/"trace.log"
                        samplein=b"2+3\nquit\n" if row["name"]=="bc" else (work/"data.txt").read_bytes()
                        cmd=[*launcher,"-f","-ttt","-qq","-s","0","-e","raw=all","-o",str(raw),"--",
                             row["executable"],*json.loads(row["args"])]
                        child=subprocess.run(cmd,input=samplein,cwd=work,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
                                             timeout=45,env={"LANG":"C","LC_ALL":"C","TZ":"UTC","PATH":PATH,"HOME":local,"TMPDIR":local})
                        trace,partial,resumed,unhandled=parse_log(raw)
                        if unhandled: raise ValueError((row["name"],unhandled[:4]))
                        if not trace: raise ValueError((row["name"],child.stderr[:240]))
                        for i,(pid,call) in enumerate(trace):
                            events.writerow([row["sha256"],repeat,i+1,pid,call])
                        logs.append(dict(name=row["name"],sha256=row["sha256"],repeat=repeat,returncode=child.returncode,
                                         n_events=len(trace),n_processes=max(pid for pid,_ in trace),unfinished=partial,
                                         resumed=resumed,unparsed=len(unhandled),trace_sha256=digest(raw),
                                         stderr_if_failure=child.stderr.decode(errors="replace")[:250] if child.returncode else ""))
                print("Completed repeat",repeat,"of",REPEATS,"for",len(selected),"unique binaries",flush=True)
        write_csv(output/"run_log.csv",logs)
        print("Eligibility:",dict(Counter(r["eligibility"] for r in manifest)),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--packages",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    collect(args.packages.resolve(),args.output.resolve())

import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from pipeline import busy, ROOT, DEFAULTS, create, execute, local, read, save

STORE = local(ROOT/os.environ.get("POLYCAM_STORAGE","data"))
UPLOADS = STORE/"uploads"
lock = threading.RLock()
active = {}
PORT = int(os.environ.get("POLYCAM_PORT", 8765))
PARTIAL = {"frames":["frames","frames.json","video.json"],
           "poses":["features.db","features.db-shm","features.db-wal","sparse","chosen","dataset","dataset.json","poses.json","sparse.ply","blocks.json"],
           "train":["exports","brush.log","model.json"]}


def run_path(key):
    if not re.fullmatch(r"[0-9a-f]{32}",key):
        raise ValueError("Invalid run ID")
    return local(STORE/key)


def launch(run):
    with lock:
        if busy(STORE/".worker.lock") or any(p.poll() is None for p in active.values()):
            raise ValueError("A reconstruction is already running")
        meta = read(run/"run.json")
        if meta["state"]=="complete":
            raise ValueError("Run already complete")
        if meta.get("stage") in PARTIAL and meta["stage"] not in meta["completed"]:
            archive = run / "attempts" / uuid.uuid4().hex
            archive.mkdir(parents=True)
            for name in PARTIAL[meta["stage"]]:
                if (run/name).exists():
                    for attempt in range(30):
                        try:
                            (run/name).rename(archive/name)
                            break
                        except PermissionError:
                            if attempt==29:
                                raise
                            time.sleep(.2)
        meta.pop("error",None)
        meta.update(state="queued")
        save(run/"run.json",meta)
        with (run/"worker.log").open("ab") as log:
            proc=subprocess.Popen([sys.executable,"-B",__file__,"worker",run.name],cwd=ROOT,
                                  stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        active[run.name]=proc


def tail(path,limit=5000):
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-limit))
        return f.read().decode("utf8","replace")


def status(run):
    m=read(run/"run.json")
    proc=active.get(run.name)
    if m["state"] in ("queued","running") and ((proc is not None and proc.poll() is not None) or (proc is None and not busy(run/".worker.lock"))):
        m.update(state="interrupted",error="Worker stopped. Resume to retry the unfinished stage.")
    for key in ("poses","model"):
        if (run/(key+".json")).exists():
            m[key]=read(run/(key+".json"))
    if (run/"frames.json").exists():
        m["selected"]=sum(bool(r["name"]) for r in read(run/"frames.json"))
    m["mesh"]=(run/"mesh.ply").exists()
    m["logs"]=tail(run/"events.jsonl",1800)+"\n"+tail(run/"worker.log",1600)+"\n"+tail(run/"brush.log",2200)
    return m


class Handler(BaseHTTPRequestHandler):
    def reply(self,data,mime="application/json",code=200):
        body=json.dumps(data).encode() if mime=="application/json" else data
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(body)

    def file(self,path):
        path=local(path)
        if not path.is_file():
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type",mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length",str(path.stat().st_size))
        self.end_headers()
        with path.open("rb") as f:
            while buf:=f.read(1<<20):
                self.wfile.write(buf)

    def do_GET(self):
        try:
            if self.headers.get("Host") not in {f"127.0.0.1:{PORT}",f"localhost:{PORT}"}:
                return self.send_error(403)
            route=urlsplit(self.path).path
            if route=="/api":
                return self.reply(dict(runs=[read(p) for p in sorted(STORE.glob("*/run.json"),key=lambda p:p.stat().st_mtime,reverse=True)],
                    videos=[str(p.relative_to(ROOT)) for d in (ROOT,UPLOADS) for p in d.glob("*") if p.suffix.lower() in (".mov",".mp4")],
                    defaults=DEFAULTS))
            parts=route.strip("/").split("/")
            if len(parts)>=2 and parts[0]=="runs":
                run=run_path(parts[1])
                if len(parts)==2:
                    return self.reply(status(run))
                if len(parts)==3 and parts[2] in ("dataset.json","poses.json","sparse.ply","run.json","landmarks.json","report.json","mesh.ply"):
                    return self.file(run/parts[2])
                if parts[2:]==["model.ply.gz"]:
                    return self.file(run/read(run/"model.json")["compressed"])
                if parts[2:]==["model.ply"]:
                    return self.file(run/read(run/"model.json")["path"])
            static={"/":"index.html","/viewer":"viewer.html","/app.js":"app.js","/viewer.js":"viewer.js","/style.css":"style.css"}
            if route in static:
                return self.file(ROOT/"src"/static[route])
            vendor={"/three.js":"three/build/three.module.js","/three.core.js":"three/build/three.core.js",
                    "/ply-loader.js":"three/examples/jsm/loaders/PLYLoader.js","/splats.js":"@mkkellogg/gaussian-splats-3d/build/gaussian-splats-3d.module.js"}
            if route in vendor:
                return self.file(ROOT/"node_modules"/vendor[route])
            self.send_error(404)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
            return
        except (OSError,ValueError,KeyError) as e:
            self.reply({"error":str(e)},code=400)

    def do_POST(self):
        try:
            hosts={f"127.0.0.1:{PORT}",f"localhost:{PORT}"}
            if self.headers.get("Host") not in hosts or self.headers.get("Origin") not in ({None}|{"http://"+h for h in hosts}):
                return self.send_error(403)
            size=int(self.headers.get("Content-Length","-1"))
            if self.path in ("/upload/mp4","/upload/mov"):
                if self.headers.get("Content-Type")!="application/octet-stream" or not 0<size<=32*(1<<30):
                    raise ValueError("Invalid video upload")
                path=UPLOADS/(uuid.uuid4().hex+"."+self.path.split("/")[-1])
                tmp=path.with_suffix(".part")
                with tmp.open("xb") as f:
                    while size:
                        buf=self.rfile.read(min(size,1<<20))
                        if not buf:
                            raise ValueError("Upload interrupted")
                        f.write(buf)
                        size-=len(buf)
                tmp.rename(path)
                return self.reply(dict(path=str(path.relative_to(ROOT))))
            if self.headers.get("Content-Type")!="application/json" or not 0<=size<=65536:
                raise ValueError("Expected a small JSON request")
            body=json.loads(self.rfile.read(size))
            with lock:
                if self.path=="/run":
                    cfg=body.get("config",{})
                    if cfg.keys()-DEFAULTS.keys():
                        raise ValueError("Unknown configuration parameter")
                    if busy(STORE/".worker.lock") or any(p.poll() is None for p in active.values()):
                        raise ValueError("A reconstruction is already running")
                    run=create(local(ROOT/body["video"]),cfg,STORE)
                    launch(run)
                elif self.path in ("/resume","/cancel"):
                    run=run_path(body["id"])
                    if self.path=="/resume":
                        launch(run)
                    else:
                        proc=active.get(run.name)
                        if not proc or proc.poll() is not None:
                            raise ValueError("No active worker for this run")
                        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],check=True,capture_output=True)
                        proc.wait()
                        m=read(run/"run.json")
                        m.update(state="cancelled")
                        save(run/"run.json",m)
                else:
                    return self.send_error(404)
            self.reply(dict(id=run.name))
        except (OSError,KeyError,TypeError,ValueError,subprocess.SubprocessError) as e:
            self.reply({"error":str(e)},code=400)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="worker":
        execute(run_path(sys.argv[2]))
    else:
        UPLOADS.mkdir(parents=True,exist_ok=True)
        print(f"Open http://127.0.0.1:{PORT}",flush=True)
        ThreadingHTTPServer(("127.0.0.1",PORT),Handler).serve_forever()

"""Integration check using frames decoded from a real recording. Preserves all artifacts."""
import json
from pathlib import Path
import sys
import time
from urllib.request import Request,urlopen

import av
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pipeline import ROOT, valid_snapshot

base="http://127.0.0.1:8765"
def api(route,data=None,mime="application/json"):
    body=json.dumps(data).encode() if data is not None and mime=="application/json" else data
    with urlopen(Request(base+route,data=body,headers={"Content-Type":mime}),timeout=90) as r:
        return json.load(r)

def wait(fn,limit=300):
    deadline=time.monotonic()+limit
    while time.monotonic()<deadline:
        if val:=fn():
            return val
        time.sleep(.35)
    raise TimeoutError("Timed out waiting for reconstruction")

def test(reference):
    clip=ROOT/"tools"/"tmp"/"upload-validation.mp4"
    frames=sorted((reference/"frames").glob("*.jpg"))
    with av.open(str(clip),"w") as out:
        stream=out.add_stream("mpeg4",rate=2)
        stream.width,stream.height=360,640
        stream.pix_fmt="yuv420p"
        stream.bit_rate=4000000
        for f in frames:
            with Image.open(f) as img:
                for packet in stream.encode(av.VideoFrame.from_image(img.resize((360,640)))):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    uploaded=api("/upload/mp4",clip.read_bytes(),"application/octet-stream")
    cfg=dict(start=0,seconds=0,fps=2,iterations=2400,resolution=640,budget=100000)
    job=api("/run",dict(video=uploaded["path"],config=cfg))
    run=ROOT/"data"/job["id"]
    def snapshot():
        state=api("/runs/"+run.name)
        if state["state"] in ("failed","complete","interrupted"):
            raise RuntimeError(state.get("error","Missed checkpoint")+' '+state["state"])
        path=run/"exports"/"export_1000.ply"
        return path.exists() and valid_snapshot(path)
    wait(snapshot)
    api("/cancel",job)
    assert api("/runs/"+run.name)["state"]=="cancelled"
    api("/resume",job)
    final=wait(lambda: (m if (m:=api("/runs/"+run.name))["state"] in ("failed","complete","interrupted") else None))
    assert final["state"]=="complete",final.get("error")
    assert any(json.loads(l).get("resumed_iteration")==1000 for l in (run/"events.jsonl").read_text().splitlines())
    print("Local MP4 upload, checkpoint cancellation and resumed training passed",run.name,flush=True)

if __name__=="__main__":
    test(ROOT/sys.argv[1])
"""Extract real engine metrics and compare runs of one capture."""
import argparse
import re
import json
from pipeline import read, save, local, ROOT


def summarize(run):
    from pycolmap import Reconstruction
    m=Reconstruction(run/"dataset"/"sparse")
    pts=list(m.points3D.values())
    save(run/"landmarks.json",dict(xyz=[float(v) for pt in pts for v in pt.xyz],
                                    rgb=[float(v)/255 for pt in pts for v in pt.color]))
    log=(run/"brush.log").read_text(encoding="utf8",errors="replace")
    evals=re.findall(r"Eval iter (\d+): PSNR ([\d.]+), ssim ([\d.]+)",log)
    events=[json.loads(line) for line in (run/"events.jsonl").read_text().splitlines()]
    report=dict(video_sha256=read(run/"video.json")["sha256"],id=run.name,
                held_out=len(read(run/"dataset.json")["validation"]),metrics=[
                    dict(iteration=int(i),psnr=float(p),ssim=float(s)) for i,p,s in evals],
                sampled_device_peak_mib=max((r["device_used_mib"] for r in events if "device_used_mib" in r),default=None),
                durations_s={r["stage"]:r["duration_s"] for r in events if "duration_s" in r},
                **read(run/"model.json"),**read(run/"poses.json"))
    save(run/"report.json", report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="+")
    reports=[summarize(local(ROOT/r)) for r in p.parse_args().runs]
    if len({r["video_sha256"] for r in reports})!=1:
        p.error("Select experiments from the same video")
    print(json.dumps(reports,indent=2))
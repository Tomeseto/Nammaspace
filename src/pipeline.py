"""Native Windows video reconstruction. Run from any directory."""
import argparse
from registry import register, resolve
import hashlib
import gzip
import json
import math
import msvcrt
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback
import uuid
from datetime import datetime, timezone
from importlib.metadata import version

import av
import numpy as np
from PIL import Image, ImageOps
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(fps=2.0, start=0.0, seconds=0.0, iterations=3000, resolution=768,
                selector='quality', matcher='sequential', pose_backend='colmap', trainer='brush', budget=250000, seed=42, eval_every=8, min_sharpness=5.0)
STAGES = ("frames", "poses", "train")


def local(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Path must be inside the project folder")
    return path


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def event(run, stage, **fields):
    with (run / "events.jsonl").open("a", encoding="utf8") as out:
        print(json.dumps(dict(time=time.time(), stage=stage, **fields)), file=out, flush=True)


def create(video, config, storage="data"):
    video = local(video)
    if not video.is_file() or video.suffix.lower() not in (".mp4", ".mov"):
        raise ValueError("Choose an existing MP4 or MOV")
    if config.keys()-DEFAULTS.keys():
        raise ValueError("Unknown configuration option")
    cfg = DEFAULTS | config
    for stage in ("selector","matcher","pose_backend","trainer"):
        resolve(stage,cfg[stage])
    for key, low, high in (("fps",0.1,30),("start",0,86400),("seconds",0,86400),
                            ("iterations",1,200000),("resolution",128,4096),
                            ("budget",1000,10000000),("eval_every",2,1000),
                            ("min_sharpness",0,10000),("seed",0,2147483647)):
        if not math.isfinite(cfg[key]) or not low <= cfg[key] <= high:
            raise ValueError(f"Invalid {key} (expected {low} to {high})")
        if isinstance(DEFAULTS[key], int) and type(cfg[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    run = local(ROOT / storage) / uuid.uuid4().hex
    run.mkdir(parents=True)
    save(run / "run.json", dict(id=run.name, created=datetime.now(timezone.utc).isoformat(),
         video=str(video), config=cfg, versions={p:version(p) for p in ("av","pycolmap","numpy","Pillow")},
         algorithms={k:cfg[k] for k in ("selector","matcher","pose_backend","trainer")},
         state="ready", completed=[]))
    return run


def extract(run, meta):
    cfg = meta["config"]
    video = Path(meta["video"])
    with video.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    with av.open(str(video)) as container:
        s = container.streams.video[0]
        save(run/"video.json", dict(sha256=digest, bytes=video.stat().st_size, width=s.width,
             height=s.height, fps=str(s.average_rate), codec=s.codec_context.name,
             duration=container.duration / av.time_base if container.duration else None,
             metadata=dict(container.metadata), stream_metadata=dict(s.metadata)))
        folder = run / "frames"
        folder.mkdir()
        start = cfg["start"]
        base = float((s.start_time or 0)*s.time_base)
        if start:
            container.seek(int((start+base)/s.time_base),stream=s)
        due = start
        previous = None
        records = []
        for frame in container.decode(s):
            if frame.pts is None:
                continue
            t = float(frame.pts * s.time_base) - base
            if cfg["seconds"] and t >= start + cfg["seconds"]:
                break
            if t + 1e-6 < due:
                continue
            due = start + (math.floor((t-start+1e-6)*cfg["fps"])+1)/cfg["fps"]
            img = frame.to_image()
            rotation = int(round(frame.rotation)) % 360
            if rotation:
                img = img.rotate(rotation, expand=True)
            gray = np.asarray(ImageOps.grayscale(img).resize((160,120)),dtype=float)
            sharp = float(np.var(4*gray[1:-1,1:-1]-gray[:-2,1:-1]-gray[2:,1:-1]-gray[1:-1,:-2]-gray[1:-1,2:]))
            duplicate = previous is not None and np.mean(np.abs(previous-gray)) < 1.0
            name = None
            if resolve("selector",cfg["selector"])(sharp, duplicate, cfg):
                name = f"{len(records):07d}.jpg"
                img.save(folder/name, quality=95)
                previous = gray
            records.append(dict(t=t, pts=frame.pts, rotation=rotation, sharpness=sharp,
                                duplicate=bool(duplicate), name=name))
            if len(records)%10 == 0:
                event(run,"frames", sampled=len(records), video_seconds=t)
        save(run/"frames.json", records)
        if sum(bool(r["name"]) for r in records)<6:
            raise ValueError("Fewer than six usable frames. Select a longer segment or lower sharpness threshold.")


def pose(run, meta):
    folder = run/"frames"
    db = run/"features.db"
    sparse = run/"sparse"
    sparse.mkdir()
    opts = pc.FeatureExtractionOptions()
    opts.max_image_size = min(1600,max(meta["config"]["resolution"],1024))
    opts.num_threads = 6
    pc.extract_features(db,folder,camera_mode=pc.CameraMode.SINGLE,
                        reader_options=pc.ImageReaderOptions(camera_model="SIMPLE_RADIAL"),
                        extraction_options=opts, device=pc.Device.cpu)
    event(run,"poses", step="sequential matching")
    match = pc.FeatureMatchingOptions()
    match.num_threads = 6
    resolve("matcher",meta["config"]["matcher"])(db,matching_options=match,device=pc.Device.cpu)
    mapping = pc.IncrementalPipelineOptions()
    mapping.num_threads = 6
    mapping.random_seed = meta["config"]["seed"]
    models = pc.incremental_mapping(db, folder, sparse, options=mapping)
    if not models:
        raise ValueError("COLMAP could not triangulate a connected model. Check overlap, translation and texture.")
    model = max(models.values(),key=lambda m:m.num_reg_images())
    names = sorted(im.name for im in model.images.values() if im.has_pose)
    missing = sorted({p.name for p in folder.glob("*.jpg")}-set(names))
    error = model.compute_mean_reprojection_error()
    report = dict(registered=len(names), unregistered=missing, components=[m.num_reg_images() for m in models.values()],
                  sparse_points=model.num_points3D(),mean_reprojection_px=error if math.isfinite(error) else None)
    save(run/"poses.json",report)
    if len(names)<6 or len(names)<0.55*(len(names)+len(missing)) or model.num_points3D()<40 or not math.isfinite(error) or error>4:
        raise ValueError(f"Pose validation failed. See poses.json: {report['registered']} registered, {report['sparse_points']} points.")
    chosen = run/"chosen"
    chosen.mkdir()
    model.write(chosen)
    dataset = run/"dataset"
    pc.undistort_images(dataset,chosen,folder,output_type="COLMAP",
                        undistort_options=pc.UndistortCameraOptions(max_image_size=meta["config"]["resolution"]))
    undist = pc.Reconstruction(dataset/"sparse")
    cameras = []
    for im in sorted(undist.images.values(),key=lambda x:x.name):
        cam = undist.cameras[im.camera_id]
        transform = im.cam_from_world().matrix()
        if not np.allclose(transform[:,:3] @ transform[:,:3].T,np.eye(3),atol=1e-5) or abs(np.linalg.det(transform[:,:3])-1)>1e-5:
            raise ValueError("Invalid rotation")
        with Image.open(dataset/"images"/im.name) as image:
            if image.size != (cam.width,cam.height):
                raise ValueError("Image dimensions differ from calibration")
        cameras.append(dict(name=im.name,K=cam.calibration_matrix().tolist(),world_to_camera=transform.tolist(),
                            center=im.projection_center().tolist(),width=cam.width,height=cam.height))
    period=meta["config"]["eval_every"]
    save(run/"dataset.json",dict(convention="OpenCV x right, y down, z forward; arbitrary world scale",
        cameras=cameras, validation=names[::period], training=[n for i,n in enumerate(names) if i%period]))
    undist.export_PLY(run/"sparse.ply")
    centers=np.array([c["center"] for c in cameras])
    distances=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    median=float(np.median(distances))
    report.update(trajectory_jump_frames=[names[i+1] for i,d in enumerate(distances) if median>0 and d>6*median],
                  median_step_scene_units=median,
                  median_track_length=float(np.median([p.track.length() for p in model.points3D.values()])))
    save(run/"poses.json",report)
    save(run/"blocks.json",dict(world="dataset.json",blocks=[dict(id="scene",cameras=names,
         camera_bounds=[centers.min(axis=0).tolist(),centers.max(axis=0).tolist()])]))


def valid_snapshot(path):
    with path.open("rb") as f:
        header=f.read(16384)
    idx=header.find(b"end_header\n")
    if idx<0:
        return False
    head=header[:idx]
    count=re.search(rb"element vertex (\d+)",head)
    props=re.findall(rb"^property (\S+) (\S+)",head,re.MULTILINE)
    return bool(count and props and b"binary_little_endian" in head and
                all(t==b"float" for t,_ in props) and
                {b"rot_0",b"opacity",b"scale_0",b"f_dc_0"}<={n for _,n in props} and
                path.stat().st_size==idx+11+int(count[1])*4*len(props))


def train(run,meta):
    exe=next((ROOT/"tools"/"brush").rglob("brush*.exe"))
    cfg=meta["config"]
    exports=run/"exports"
    exports.mkdir(exist_ok=True)
    args=[str(exe),str(run/"dataset"),"--total-steps",str(cfg["iterations"]),
          "--max-resolution",str(cfg["resolution"]),"--max-splats",str(cfg["budget"]),
          "--eval-split-every",str(cfg["eval_every"]),"--seed",str(cfg["seed"]),
          "--eval-every",str(cfg["iterations"]),"--eval-save-to-disk",
          "--export-every",str(min(1000,cfg["iterations"])),"--export-path",str(exports)]
    # The server archives unfinished-stage outputs before retry. Select a complete binary PLY.
    snapshots=[]
    for path in (run/"attempts").glob("*/exports/export_*.ply"):
        match=re.fullmatch(r"export_(\d+)",path.stem)
        if match and 0<int(match[1])<cfg["iterations"] and valid_snapshot(path):
            snapshots.append((int(match[1]),path))
    if snapshots:
        iteration,checkpoint=max(snapshots)
        init=run/"dataset"/"init.ply"
        shutil.copyfile(checkpoint,init)
        args.extend(["--start-iter",str(iteration)])
        event(run,"train",resumed_iteration=iteration,checkpoint=str(checkpoint.relative_to(run)))
    env=os.environ | {"RUST_LOG":"warn,brush_cli=info,brush_process::train_stream=info","NO_COLOR":"1"}
    with (run/"brush.log").open("w",encoding="utf8") as log:
        proc=subprocess.Popen(args,cwd=run,stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            while proc.poll() is None:
                usage=subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                                     capture_output=True,text=True,check=False)
                if usage.stdout.strip().isdigit():
                    event(run,"train", device_used_mib=int(usage.stdout.strip()))
                time.sleep(2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Brush exited {proc.returncode}. Inspect brush.log; reduce resolution and budget for GPU memory errors.")
    candidates = list(exports.rglob("*.ply"))
    if not candidates:
        raise ValueError("Trainer completed without a PLY export")
    final=max(candidates,key=lambda p:p.stat().st_mtime_ns)
    with final.open("rb") as f:
        header=f.read(8192).split(b"end_header")[0]
    count=re.search(rb"element vertex (\d+)",header)
    if not count or int(count[1])<1 or not all(s in header for s in (b"scale_0",b"rot_0",b"opacity",b"f_dc_0")):
        raise ValueError("Export lacks Gaussian parameters")
    compressed=final.with_suffix(".ply.gz")
    with final.open("rb") as source,gzip.open(compressed,"wb",compresslevel=3) as target:
        shutil.copyfileobj(source,target)
    save(run/"model.json",dict(path=str(final.relative_to(run)),gaussians=int(count[1]),bytes=final.stat().st_size,
                               compressed=str(compressed.relative_to(run))))


register("selector","quality",lambda sharp,dup,cfg: sharp >= cfg["min_sharpness"] and not dup)
register("selector","uniform",lambda sharp,dup,cfg: True)
register("matcher","sequential",pc.match_sequential)
register("matcher","exhaustive",pc.match_exhaustive)
register("pose_backend","colmap",pose)
register("trainer","brush",train)


@contextmanager
def lease(path):
    with path.open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def busy(path):
    if not path.exists():
        return False
    try:
        with lease(path):
            return False
    except OSError:
        return True


def execute(run, until="train"):
    with lease(run.parent/".worker.lock"), lease(run/".worker.lock"):
        _execute(run,until)


def _execute(run, until):
    meta=read(run/"run.json")
    cfg = DEFAULTS | meta["config"]
    meta["config"] = cfg
    for stage,adapter in zip(STAGES,(extract,resolve("pose_backend",cfg["pose_backend"]),resolve("trainer",cfg["trainer"]))):
        if stage in meta["completed"]:
            if stage == until and until != "train":
                return
            continue
        started=time.time()
        meta.update(state="running",stage=stage)
        save(run/"run.json",meta)
        try:
            adapter(run,meta)
        except Exception as exc:
            meta.update(state="failed",error=str(exc))
            event(run,stage,error=traceback.format_exc())
            save(run/"run.json",meta)
            raise
        meta["completed"].append(stage)
        event(run,stage,duration_s=time.time()-started)
        if stage==until and until!="train":
            meta.update(state="ready")
            save(run/"run.json",meta)
            return
    from report import summarize
    try:
        summarize(run)
    except Exception as exc:
        meta.update(state="failed",error=f"Report generation failed: {exc}")
        save(run/"run.json",meta)
        raise
    meta.update(state="complete")
    save(run/"run.json",meta)


if __name__=="__main__":
    import sys
    sys.modules["pipeline"]=sys.modules[__name__]
    parser=argparse.ArgumentParser()
    parser.add_argument("video",nargs="?")
    parser.add_argument("--run", help="Continue a ready experiment from its manifest")
    parser.add_argument("--config", help="JSON configuration file")
    parser.add_argument("--until",choices=STAGES,default="train")
    for key,default in DEFAULTS.items():
        parser.add_argument("--"+key.replace("_","-"),type=type(default),default=argparse.SUPPRESS)
    p=vars(parser.parse_args())
    video=p.pop("video")
    existing=p.pop("run")
    config_path=p.pop("config")
    until=p.pop("until")
    if existing:
        if video or config_path or p:
            parser.error("Existing runs use their saved configuration")
        run=local(ROOT/existing)
        if read(run/"run.json")["state"]!="ready":
            parser.error("Continue a ready run or use the dashboard to retry an interrupted stage")
    else:
        if not video:
            parser.error("Supply a video or --run")
        run=create(video,(read(local(config_path)) if config_path else {})|p)
    print(run,flush=True)
    execute(run,until)

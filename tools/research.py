"""Refresh official repository metadata for the candidate technology register."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import Request,urlopen

groups={
"Video":"FFmpeg/FFmpeg opencv/opencv PyAV-Org/PyAV facebookresearch/co-tracker facebookresearch/sam2",
"Poses":"colmap/colmap colmap/glomap cvg/Hierarchical-Localization Shiaoming/ALIKED cvg/LightGlue Parskatt/RoMa",
"Geometry priors":"facebookresearch/vggt naver/mast3r rmurai0610/MASt3R-SLAM ByteDance-Seed/Depth-Anything-3 DepthAnything/Video-Depth-Anything microsoft/MoGe facebookresearch/map-anything",
"Training":"nerfstudio-project/gsplat nerfstudio-project/nerfstudio MrNeRF/LichtFeld-Studio ArthurBrussee/brush pierotofy/OpenSplat",
"Fidelity":"TY424/AbsGS autonomousvision/mip-splatting nv-tlabs/3dgrut maturk/dn-splatter hbb1/2d-gaussian-splatting Anttwo/SuGaR city-super/Scaffold-GS",
"Buildings":"graphdeco-inria/hierarchical-3d-gaussians city-super/Octree-GS",
"Geometry and mesh":"isl-org/Open3D cdcseacave/openMVS Anttwo/MILo",
"Rendering":"mrdoob/three.js sparkjsdev/spark playcanvas/engine playcanvas/supersplat nianticlabs/spz playcanvas/splat-transform KhronosGroup/glTF mkkellogg/GaussianSplats3D"}
def inspect(pair):
    group,repo=pair
    try:
        req=Request("https://api.github.com/repos/"+repo,headers={"User-Agent":"local-reconstruction-research"})
        with urlopen(req,timeout=10) as src:
            obj=json.load(src)
        result=dict(group=group,repo=repo,url=obj["html_url"],description=obj["description"],code_license=(obj["license"] or {}).get("spdx_id","unclassified"),archived=obj["archived"])
    except Exception as exc:
        result=dict(group=group,repo=repo,url="https://github.com/"+repo,error=str(exc))
    return result

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(inspect,[(group,repo) for group,repos in groups.items() for repo in repos.split()]))
    (Path(__file__).resolve().parents[1]/"research-sources.json").write_text(json.dumps(records,indent=2),encoding="utf8")
    print(len(records),"candidate records;",sum("error" in r for r in records),"unresolved")

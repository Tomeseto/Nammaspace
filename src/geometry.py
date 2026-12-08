"""Optional CUDA-enabled COLMAP MVS, fusion and mesh in the dataset world frame."""
import argparse
from pathlib import Path
import pycolmap as pc
from pipeline import local, read, ROOT, event


def reconstruct(run):
    if not pc.has_cuda:
        raise RuntimeError("This pycolmap build has no CUDA PatchMatch. Use a compatible CUDA build for optional dense geometry.")
    dataset=run/"dataset"
    if not (dataset/"sparse"/"images.bin").exists():
        raise ValueError("Finish the pose stage first")
    cloud=run/"dense.ply"
    mesh=run/"mesh.ply"
    if mesh.exists() or cloud.exists():
        raise FileExistsError("This experiment already has dense outputs")
    event(run,"depth",backend="colmap-patchmatch")
    pc.patch_match_stereo(dataset)
    event(run,"fusion",backend="colmap-stereo")
    pc.stereo_fusion(cloud,dataset,output_type="ply")
    event(run,"mesh",backend="poisson")
    pc.poisson_meshing(cloud,mesh)
    return mesh


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run")
    reconstruct(local(ROOT/p.parse_args().run))
import unittest
from pathlib import Path
import sys
import tempfile
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pipeline import ROOT, create, local, read, save
from registry import register, resolve
from server import run_path


class Contracts(unittest.TestCase):
    def test_root_boundary(self):
        with self.assertRaises(ValueError):
            local(ROOT.parent/"elsewhere.mp4")
        self.assertEqual(local(ROOT/"x.mov"),ROOT/"x.mov")

    def test_invalid_id(self):
        for value in ("../","../../setup.ps1","a"*31,"a"*33):
            with self.assertRaises(ValueError):
                run_path(value)

    def test_create_reproducible_distinct_runs(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tools"/"tmp") as temp:
            tmp=Path(temp)
            video=tmp/"sample.mov"
            video.touch()
            a=create(video,{"iterations":50},tmp)
            b=create(video,{"iterations":50},tmp)
            self.assertNotEqual(a,b)
            self.assertEqual(read(a/"run.json")["config"],read(b/"run.json")["config"])
            for cfg in ({"fps":0},{"budget":-100},{"start":float("nan")},{"iterations":1.5}):
                with self.assertRaises(ValueError):
                    create(video,cfg,tmp)

    def test_plugin_dispatch(self):
        register("test","identity",lambda x:x)
        self.assertEqual(resolve("test","identity")(3),3)
        with self.assertRaises(ValueError):
            resolve("test","absent")


if __name__=="__main__":
    unittest.main()
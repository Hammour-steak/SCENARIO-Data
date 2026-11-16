
"""Checks of a downloaded benchmark release."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from benchmark.validate import validate_release
ROOT=Path(__file__).resolve().parents[1]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
class BenchmarkMediaTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"benchmark";self.root.mkdir()
        self.canonical=Path(self.tmp.name)/"canonical.json"
        data=json.loads((ROOT/"benchmark/selection.json").read_text())
        self.write("payload.bin","payload")
        self.write("controls/payload.bin","payload")
        h=sha(self.root/"payload.bin")
        entries=[];controls=[]
        for e in data["entries"]:
            keys=("target","first_frame","scene","points","background","roi_plan")
            s=dict(e)
            s.update(schema="scenario.benchmark.sample",
                     paths={k:"payload.bin" for k in keys},hashes={k:h for k in keys})
            rel="conditions/"+e["case_id"]+"/sample.json";self.write(rel,s)
            self.write("sweep/gt/"+e["case_id"]+".npz","payload")
            entries.append(dict(case_id=e["case_id"],sample=rel))
            methods={k:{"files":{"payload":{"path":"payload.bin","sha256":h}}}
                     for k in ("das","vace_trajectory","vace_depth")}
            controls.append(dict(case_id=e["case_id"],sample_id=e["sample_id"],methods=methods))
        self.write("selection.json",data);self.canonical.write_bytes((self.root/"selection.json").read_bytes())
        self.write("controls/manifest.json",dict(schema="scenario.benchmark.controls",entries=controls))
        self.write("manifest.json",dict(schema="scenario.benchmark.release",sample_count=180,
                   selection_sha256=sha(self.canonical),entries=entries))
        self.seal()
    def write(self,rel,value):
        p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(value if isinstance(value,str) else json.dumps(value))
    def seal(self):
        files=[dict(path=p.relative_to(self.root).as_posix(),size=p.stat().st_size,sha256=sha(p))
               for p in self.root.rglob("*") if p.is_file() and p not in
               [self.root/"manifest.json",self.root/"checksums.json"]]
        self.write("checksums.json",dict(files=files))
        p=self.root/"manifest.json";j=json.loads(p.read_text())
        j.update(checksums_sha256=sha(self.root/"checksums.json"),controls_sha256=sha(self.root/"controls/manifest.json"))
        self.write("manifest.json",j)
    def check(self): return validate_release(self.root,self.canonical)
    def test_valid_release(self):
        self.assertEqual(self.check()["cases"],180)
    def test_changed_payload(self):
        self.write("payload.bin","changed")
        with self.assertRaisesRegex(ValueError,"changed"):self.check()
    def test_unlisted_file(self):
        self.write("videos/unlisted.mp4","extra")
        with self.assertRaisesRegex(ValueError,"unlisted"):self.check()
    def test_path_traversal(self):
        p=self.root/"checksums.json";j=json.loads(p.read_text());j["files"][0]["path"]="../outside"
        self.write("checksums.json",j)
        q=json.loads((self.root/"manifest.json").read_text());q["checksums_sha256"]=sha(p);self.write("manifest.json",q)
        with self.assertRaisesRegex(ValueError,"escapes"):self.check()
    def test_missing_controls(self):
        p=self.root/"controls/manifest.json";j=json.loads(p.read_text());j["entries"].pop();self.write("controls/manifest.json",j);self.seal()
        with self.assertRaisesRegex(ValueError,"cases differ"):self.check()
    def test_changed_sample_target(self):
        p=next((self.root/"conditions").glob("*/sample.json"));j=json.loads(p.read_text());j["target_object_id"]="other"
        self.write(p.relative_to(self.root).as_posix(),j);self.seal()
        with self.assertRaisesRegex(ValueError,"Sample differs"):self.check()
    def test_different_selection(self):
        self.write("selection.json",{})
        with self.assertRaisesRegex(ValueError,"selection"):self.check()

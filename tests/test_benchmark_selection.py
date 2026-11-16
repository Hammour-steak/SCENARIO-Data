"""Benchmark selection and sweep-group checks."""
import copy
import json
from pathlib import Path
import unittest

from benchmark.validate import validate_selection, groups_from_selection

ROOT=Path(__file__).resolve().parents[1]


class BenchmarkSelectionTest(unittest.TestCase):
    def setUp(self):
        self.selection=json.loads((ROOT/"benchmark/selection.json").read_text())

    def test_scope_and_scoring_groups(self):
        result=validate_selection(self.selection)
        self.assertEqual((result["cases"],result["groups"]),(180,60))
        groups=groups_from_selection(self.selection)
        self.assertEqual(len(groups),60)
        self.assertTrue(all(len(g["levels"])==2 for g in groups))
        self.assertEqual(len({c["case_id"] for g in groups for c in [g["base"]]+g["levels"]}),180)

    def test_sample_ids_and_targets_bind_each_group(self):
        for g in groups_from_selection(self.selection):
            self.assertIn(g["target_object_id"],g["object_ids"])
            self.assertLess(g["levels"][0]["value"],g["base"]["value"])
            self.assertGreater(g["levels"][1]["value"],g["base"]["value"])

    def test_missing_or_duplicate_case_is_rejected(self):
        for mode in ("missing","duplicate"):
            data=copy.deepcopy(self.selection)
            if mode=="missing":data["entries"].pop()
            else:data["entries"][1]=data["entries"][0]
            with self.assertRaises(ValueError):validate_selection(data)

    def test_changed_parameter_target_is_rejected(self):
        self.selection["entries"][1]["target_object_id"]="missing"
        with self.assertRaisesRegex(ValueError,"target"):validate_selection(self.selection)

    def test_cross_base_sweep_is_rejected(self):
        self.selection["entries"][1]["base_scene_id"]="another_base"
        with self.assertRaisesRegex(ValueError,"base_scene_id"):validate_selection(self.selection)

    def test_sweep_sample_must_match_base(self):
        self.selection["entries"][1]["sample_id"]="different__sweep_object_a_contact_restitution_00"
        with self.assertRaisesRegex(ValueError,"base"):validate_selection(self.selection)

    def test_equal_level_or_invalid_number_is_rejected(self):
        for value in (self.selection["entries"][0]["value"],float("nan"),float("inf"),True):
            data=copy.deepcopy(self.selection);data["entries"][1]["value"]=value
            with self.assertRaises(ValueError):validate_selection(data)

    def test_order_and_seed_are_checked(self):
        for field,value in (("seed",1),("role","high"),("slot",2)):
            data=copy.deepcopy(self.selection);data["entries"][0][field]=value
            with self.assertRaises(ValueError):validate_selection(data)

    def test_selection_has_no_machine_paths(self):
        for entry in self.selection["entries"]:
            self.assertNotIn("source_paths",entry)
            self.assertNotIn("source_hashes",entry)


if __name__=="__main__":
    unittest.main()

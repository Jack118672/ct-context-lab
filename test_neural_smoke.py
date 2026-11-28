"""Download-free CPU/DICOM execution checks on fully synthetic fixtures.

These tests measure software behavior, not medical accuracy. CI must set
REQUIRE_NEURAL_TESTS=1 to fail when torch, torchvision, or pydicom is missing.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


MISSING_DEPENDENCIES = [
    name for name in ("torch", "torchvision", "pydicom")
    if importlib.util.find_spec(name) is None
]
if MISSING_DEPENDENCIES and os.environ.get("REQUIRE_NEURAL_TESTS") == "1":
    raise RuntimeError(
        "Required neural/DICOM smoke dependencies are missing: "
        + ", ".join(MISSING_DEPENDENCIES)
    )


@unittest.skipIf(
    bool(MISSING_DEPENDENCIES),
    "Neural/DICOM execution unavailable; missing " + ", ".join(MISSING_DEPENDENCIES),
)
class NeuralSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import torchvision  # noqa: F401 — incompatible installations must fail.
        import pydicom
        import ct_pipeline

        cls.torch = torch
        cls.pydicom = pydicom
        cls.pipeline = ct_pipeline
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ct-neural-smoke-")
        self.root = Path(self.temporary.name)
        self.pipeline.read_windowed.cache_clear()

    def tearDown(self):
        self.pipeline.read_windowed.cache_clear()
        self.temporary.cleanup()

    def write_synthetic_slice(self, name, hu, z, study, series):
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

        path = self.root / f"{name}.dcm"
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = generate_uid()
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.PatientID = "SYNTHETIC_ONLY"
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
        ds.Modality = "CT"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.ImagePositionPatient = [0.0, 0.0, float(z)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing, ds.SliceThickness = [0.7, 0.7], 5.0
        ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1000.0
        ds.Rows, ds.Columns = 64, 64
        ds.SamplesPerPixel = 1
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.PixelData = np.full((64, 64), int(hu + 1000), dtype="<i2").tobytes()
        ds.save_as(path, enforce_file_format=True)
        return path

    def test_uncompressed_dicom_decoding_and_nine_channel_inputs(self):
        from pydicom.uid import generate_uid

        c, torch = self.pipeline, self.torch
        study, series = generate_uid(), generate_uid()
        rows = []
        for index, (name, hu) in enumerate((("previous", 0), ("center", 40), ("next", 80))):
            path = self.write_synthetic_slice(name, hu, index * 5, study, series)
            decoded = self.pydicom.dcmread(path)
            windowed = c.read_windowed(str(path), 64)
            self.assertEqual(windowed.shape, (3, 64, 64))
            # The first fixed window spans 0–80 HU: 0, 40, and 80 map to 0, .5, and 1.
            np.testing.assert_allclose(windowed[0], hu / 80.0, rtol=0, atol=1e-6)
            rows.append({
                "image_id": name, "path": str(path), "split": "test",
                **c.header_geometry(decoded),
                **{label: int(name == "center" and label in ("any", "subdural"))
                   for label in c.LABELS},
            })
        manifest, exclusions = c.connect_neighbors(pd.DataFrame(rows))
        self.assertEqual(exclusions, [])
        c.validate_manifest(manifest)
        center_index = int(np.flatnonzero(manifest.image_id.to_numpy() == "center")[0])
        single, labels = c.SliceDataset(manifest, "test", "single", 64)[center_index]
        repeated, repeated_labels = c.SliceDataset(manifest, "test", "repeated", 64)[center_index]
        context, context_labels = c.SliceDataset(manifest, "test", "context", 64)[center_index]
        stressed, _ = c.SliceDataset(
            manifest, "test", "context", 64, missing_probability=1.0
        )[center_index]
        self.assertEqual(tuple(single.shape), (3, 64, 64))
        self.assertEqual(tuple(context.shape), (9, 64, 64))
        for offset in (0, 3, 6):
            torch.testing.assert_close(repeated[offset:offset+3], single)
        torch.testing.assert_close(context[3:6], single)
        self.assertFalse(torch.equal(context[:3], single))
        self.assertFalse(torch.equal(context[6:9], single))
        torch.testing.assert_close(stressed, repeated, rtol=0, atol=0)
        torch.testing.assert_close(labels, torch.tensor([1., 0., 0., 0., 0., 1.]))
        torch.testing.assert_close(context_labels, repeated_labels)

    def test_expanded_initialization_preserves_repeated_input_response(self):
        c, torch = self.pipeline, self.torch
        torch.manual_seed(3107)
        single = c.make_model("single", pretrained=False).cpu()
        torch.manual_seed(3107)
        repeated = c.make_model("repeated", pretrained=False).cpu()
        torch.manual_seed(3107)
        context = c.make_model("context", pretrained=False).cpu()
        expected_weight = single.conv1.weight.detach().repeat(1, 3, 1, 1) / 3.0
        torch.testing.assert_close(repeated.conv1.weight, expected_weight, rtol=0, atol=0)
        for name, weight in repeated.state_dict().items():
            torch.testing.assert_close(weight, context.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(
            sum(p.numel() for p in repeated.parameters()),
            sum(p.numel() for p in context.parameters()),
        )
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            expected = single.conv1(x)
            actual = repeated.conv1(x.repeat(1, 3, 1, 1))
        # Summation order differs between 3- and 9-channel convolution kernels.
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_cpu_optimizer_step_and_checkpoint_roundtrip(self):
        c, torch = self.pipeline, self.torch
        torch.manual_seed(3107)
        model = c.make_model("context", pretrained=False).cpu()
        model.train()
        images = torch.randn(2, 9, 64, 64)
        targets = torch.tensor([[0., 0., 0., 0., 0., 0.], [1., 0., 0., 0., 0., 1.]])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        old_head = model.fc.weight.detach().clone()
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 6))
        loss = torch.nn.BCEWithLogitsLoss()(logits, targets)
        self.assertTrue(torch.isfinite(loss).item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(model.conv1.weight.grad)
        self.assertTrue(torch.isfinite(model.conv1.weight.grad).all().item())
        optimizer.step()
        self.assertFalse(torch.equal(old_head, model.fc.weight.detach()))
        model.eval()
        with torch.no_grad():
            before_save = torch.sigmoid(model(images))
        self.assertTrue(torch.isfinite(before_save).all().item())
        self.assertTrue(((before_save >= 0) & (before_save <= 1)).all().item())
        config = {"mode": "context", "labels": c.LABELS, "size": 64,
                  "seed": 3107, "manifest_sha256": "synthetic-fixture-only"}
        path = self.root / "synthetic_checkpoint.pt"
        torch.save({"state_dict": model.state_dict(), "config": config, "epoch": 1}, path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        restored = c.make_model(checkpoint["config"]["mode"], pretrained=False).cpu()
        restored.load_state_dict(checkpoint["state_dict"])
        restored.eval()
        with torch.no_grad():
            after_load = torch.sigmoid(restored(images))
        torch.testing.assert_close(after_load, before_save, rtol=0, atol=0)
        self.assertEqual(checkpoint["config"]["labels"], c.LABELS)


if __name__ == "__main__":
    unittest.main(verbosity=2)

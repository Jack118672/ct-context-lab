#!/usr/bin/env python3
"""Research-only CT slice classification. No clinical performance is implied."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

LABELS = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
WINDOWS = [(40.0, 80.0), (80.0, 200.0), (40.0, 380.0)]
SPLITS = ["train", "val", "cal", "test"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def versions():
    result = {}
    for name in ["numpy", "pandas", "scikit-learn", "Pillow", "pydicom", "torch", "torchvision"]:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def new_directory(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=False)
    return p


def load_labels(path):
    raw = pd.read_csv(path, dtype={"ID": str})
    if not {"ID", "Label"}.issubset(raw):
        raise ValueError("Labels require ID and Label columns.")
    if raw.ID.isna().any() or not raw.Label.isin([0, 1]).all():
        raise ValueError("Missing IDs or nonbinary labels.")
    pairs = raw.ID.str.rsplit("_", n=1, expand=True)
    if pairs.shape[1] != 2 or pairs.isna().any().any():
        raise ValueError("Every ID must end with an underscore and a subtype.")
    raw["image_id"], raw["subtype"] = pairs[0], pairs[1]
    if set(raw.subtype) != set(LABELS):
        raise ValueError("Expected exactly the six RSNA label names.")
    if (raw.groupby(["image_id", "subtype"]).Label.nunique() > 1).any():
        raise ValueError("Conflicting duplicate labels; resolve them before preparing data.")
    n_duplicates = len(raw) - len(raw.drop_duplicates(["image_id", "subtype"]))
    wide = raw.drop_duplicates(["image_id", "subtype"]).pivot(
        index="image_id", columns="subtype", values="Label")[LABELS]
    if wide.isna().any().any():
        raise ValueError("Every image must have all six labels.")
    if (wide["any"] != wide[LABELS[1:]].max(axis=1)).any():
        raise ValueError("The any label disagrees with the logical OR of the subtypes.")
    return wide.reset_index(), int(n_duplicates)


def header_geometry(ds):
    required = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "ImagePositionPatient",
                "ImageOrientationPatient", "RescaleSlope", "RescaleIntercept"]
    if any(not hasattr(ds, k) or str(getattr(ds, k)).strip() == "" for k in required):
        raise ValueError("missing_required_header")
    if str(getattr(ds, "Modality", "")) != "CT":
        raise ValueError("not_ct")
    if str(getattr(ds, "PhotometricInterpretation", "")) != "MONOCHROME2":
        raise ValueError("unsupported_photometric_interpretation")
    if int(getattr(ds, "NumberOfFrames", 1)) != 1 or int(getattr(ds, "SamplesPerPixel", 1)) != 1:
        raise ValueError("not_single_frame_grayscale")
    if any(x in str(getattr(ds, "ImageType", "")).upper() for x in ["SCOUT", "LOCALIZER"]):
        raise ValueError("localizer")
    slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
    if not np.isfinite([slope, intercept]).all() or slope <= 0:
        raise ValueError("invalid_rescale")
    if hasattr(ds, "ModalityLUTSequence"):
        raise ValueError("modality_lut_not_supported_by_linear_pipeline")
    orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
    position = np.asarray(ds.ImagePositionPatient, dtype=float)
    if orientation.shape != (6,) or position.shape != (3,) or not np.isfinite(
            np.r_[orientation, position]).all():
        raise ValueError("invalid_geometry")
    row, col = orientation[:3], orientation[3:]
    if abs(np.linalg.norm(row) - 1) > 0.01 or abs(np.linalg.norm(col) - 1) > 0.01 or abs(row @ col) > 0.01:
        raise ValueError("invalid_direction_cosines")
    normal = np.cross(row, col)
    normal /= np.linalg.norm(normal)
    return {"patient_id": str(ds.PatientID), "study_id": str(ds.StudyInstanceUID),
            "series_id": str(ds.SeriesInstanceUID), "z": float(position @ normal),
            "nx": float(normal[0]), "ny": float(normal[1]), "nz": float(normal[2]),
            **{f"iop_{i}": float(v) for i, v in enumerate(orientation)},
            "slope": slope, "intercept": intercept}


def connect_neighbors(frame, max_gap_mm=10.0, gap_ratio=1.5):
    """Exclude inconsistent series; replicate center at boundaries and large gaps."""
    pieces, exclusions = [], []
    for series_id, group in frame.groupby("series_id", sort=True):
        group = group.sort_values("z").copy()
        normals = group[["nx", "ny", "nz"]].to_numpy()
        orientations = group[[f"iop_{i}" for i in range(6)]].to_numpy()
        row_vectors, col_vectors = orientations[:, :3], orientations[:, 3:]
        row_vectors = row_vectors / np.linalg.norm(row_vectors, axis=1, keepdims=True)
        col_vectors = col_vectors / np.linalg.norm(col_vectors, axis=1, keepdims=True)
        bad = group.patient_id.nunique() != 1 or group.study_id.nunique() != 1
        bad |= bool(np.any(normals @ normals[0] < 0.9995))
        # A shared normal alone cannot detect a 180-degree in-plane rotation.
        bad |= bool(np.any(row_vectors @ row_vectors[0] < 0.9995))
        bad |= bool(np.any(col_vectors @ col_vectors[0] < 0.9995))
        gaps = np.diff(group.z.to_numpy())
        bad |= bool(np.any(gaps < 0.001))
        if bad:
            exclusions.extend({"image_id": x, "reason": "inconsistent_or_duplicate_series_geometry"}
                              for x in group.image_id)
            continue
        spacing = float(np.median(gaps)) if len(gaps) else 0.0
        permitted = min(max_gap_mm, gap_ratio * spacing) if spacing else 0.0
        ids = group.image_id.to_list()
        group["previous_id"] = [ids[i-1] if i > 0 and gaps[i-1] <= permitted else ids[i]
                                for i in range(len(ids))]
        group["next_id"] = [ids[i+1] if i < len(ids)-1 and gaps[i] <= permitted else ids[i]
                            for i in range(len(ids))]
        group["neighbor_gap_limit_mm"] = permitted
        pieces.append(group)
    if not pieces:
        raise ValueError("No usable series after geometry audit.")
    return pd.concat(pieces, ignore_index=True), exclusions


def split_patients(frame, seed):
    patients = frame.groupby("patient_id", sort=True)["any"].max().reset_index()
    # Stratification controls only patient-level any-bleed prevalence; audit all subtypes.
    def split(table, count, state):
        return train_test_split(table, test_size=count, random_state=state,
                                stratify=table["any"])
    n = len(patients)
    n_train, n_val, n_cal = int(n * .65), int(n * .15), int(n * .10)
    n_test = n - n_train - n_val - n_cal
    try:
        train, rest = split(patients, n-n_train, seed)
        val, held = split(rest, n_cal+n_test, seed + 1)
        cal, test = split(held, n_test, seed + 2)
    except ValueError as e:
        raise ValueError("Too few positive/negative patients for stratified four-way splitting. "
                         "Use a larger patient cohort; do not fall back to image splitting.") from e
    assignment = {p: s for s, part in zip(SPLITS, [train, val, cal, test]) for p in part.patient_id}
    result = frame.copy()
    result["split"] = result.patient_id.map(assignment)
    validate_manifest(result)
    return result


def validate_manifest(frame):
    required = ["image_id", "patient_id", "study_id", "series_id", "path", "split",
                "previous_id", "next_id"] + LABELS
    if not set(required).issubset(frame):
        raise ValueError("Incomplete manifest schema.")
    if frame[required].isna().any().any() or frame.image_id.duplicated().any():
        raise ValueError("Missing manifest values or duplicate image IDs.")
    for col in ["patient_id", "study_id", "series_id", "path"]:
        if frame[col].astype(str).str.strip().eq("").any():
            raise ValueError("Blank identity or path in manifest.")
    if not frame.split.isin(SPLITS).all() or frame.groupby("patient_id").split.nunique().max() != 1:
        raise ValueError("Invalid split or patient leakage.")
    for key in ["study_id", "series_id"]:
        if (frame.groupby(key).patient_id.nunique() != 1).any():
            raise ValueError("A study or series is assigned to different patients.")
    if not frame[LABELS].isin([0, 1]).all().all():
        raise ValueError("Invalid labels in manifest.")
    indexed = frame.set_index("image_id")
    for neighbor in ["previous_id", "next_id"]:
        if not frame[neighbor].isin(indexed.index).all():
            raise ValueError("Neighbor points outside the manifest.")
        other = indexed.loc[frame[neighbor].tolist()]
        for key in ["patient_id", "study_id", "series_id", "split"]:
            if not np.array_equal(frame[key].to_numpy(), other[key].to_numpy()):
                raise ValueError("Neighbor crosses a patient, study, series or split.")


def read_manifest(path):
    frame = pd.read_csv(path, dtype={k: str for k in ["image_id", "patient_id", "study_id",
                                                   "series_id", "previous_id", "next_id"]})
    validate_manifest(frame)
    return frame


def prepare(args):
    import pydicom
    labels, duplicates = load_labels(args.labels)
    root = Path(args.dicom_root).resolve()
    index = {}
    for p in root.rglob("*.dcm"):
        if p.stem in index:
            raise ValueError(f"Duplicate DICOM filename stem: {p.stem}")
        index[p.stem] = p
    records, excluded = [], []
    for row in labels.to_dict("records"):
        image_id = row["image_id"]
        try:
            path = index[image_id]
            ds = pydicom.dcmread(path, stop_before_pixels=True)
            records.append({**row, **header_geometry(ds), "path": str(path)})
        except KeyError:
            excluded.append({"image_id": image_id, "reason": "missing_file"})
        except Exception as e:
            excluded.append({"image_id": image_id, "reason": str(e)[:200]})
    if not records:
        raise ValueError("No readable DICOM headers with complete labels.")
    frame, geometry_exclusions = connect_neighbors(pd.DataFrame(records), args.max_gap_mm, args.gap_ratio)
    excluded.extend(geometry_exclusions)
    if args.max_patients:
        ids = np.array(sorted(frame.patient_id.unique()))
        selected = set(np.random.default_rng(args.seed).choice(ids, min(len(ids), args.max_patients), replace=False))
        frame = frame[frame.patient_id.isin(selected)].copy()
    frame = split_patients(frame, args.seed)
    out = new_directory(args.output)
    frame.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(excluded, columns=["image_id", "reason"]).to_csv(out / "exclusions.csv", index=False)
    counts = {s: {"slices": int(len(part)), "patients": int(part.patient_id.nunique()),
                  "positives": {c: int(part[c].sum()) for c in LABELS}}
              for s, part in frame.groupby("split")}
    write_json(out / "audit.json", {"seed": args.seed, "nominal_split_fractions": [0.65, 0.15, 0.10, 0.10],
        "labels_sha256": file_hash(args.labels), "manifest_sha256": file_hash(out / "manifest.csv"),
        "identical_label_duplicates_removed": duplicates, "excluded_slices": len(excluded),
        "center_replicated_previous": int((frame.image_id == frame.previous_id).sum()),
        "center_replicated_next": int((frame.image_id == frame.next_id).sum()),
        "cohort_is_complete_studies": False, "counts": counts, "versions": versions(),
        "note": "Patient subset is sampled uniformly before splitting. Exclusions are logged. "
                "No examination-level claim is supported by this slice pipeline."})
    print(f"Prepared {len(frame)} slices from {frame.patient_id.nunique()} patients: {out}")


def window_hu(pixels, slope, intercept):
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.ndim != 2 or not np.isfinite(pixels).all() or not np.isfinite([slope, intercept]).all() or slope <= 0:
        raise ValueError("Invalid pixel array or HU transform.")
    hu = pixels * slope + intercept
    return np.stack([np.clip((hu - (level-width/2)) / width, 0, 1) for level, width in WINDOWS])


def pad_resize(channels, size):
    _, h, w = channels.shape
    side = max(h, w)
    canvas = np.zeros((len(channels), side, side), dtype=np.float32)
    canvas[:, (side-h)//2:(side-h)//2+h, (side-w)//2:(side-w)//2+w] = channels
    return np.stack([np.asarray(Image.fromarray(x).resize((size, size), Image.Resampling.BILINEAR))
                     for x in canvas]).astype(np.float32)


@lru_cache(maxsize=32)
def read_windowed(path, size):
    import pydicom
    ds = pydicom.dcmread(path)
    header_geometry(ds)
    pixels = ds.pixel_array.astype(np.float32)
    # Padding is background, never a source of brightness after rescaling.
    if hasattr(ds, "PixelPaddingValue"):
        lo = float(ds.PixelPaddingValue)
        hi = float(getattr(ds, "PixelPaddingRangeLimit", lo))
        mask = (pixels >= min(lo, hi)) & (pixels <= max(lo, hi))
        pixels[mask] = (-1000 - float(ds.RescaleIntercept)) / float(ds.RescaleSlope)
    return pad_resize(window_hu(pixels, float(ds.RescaleSlope), float(ds.RescaleIntercept)), size)


def missing_neighbor(image_id, side, probability, seed):
    digest = hashlib.sha256(f"{seed}|{image_id}|{side}".encode()).digest()
    uniform = int.from_bytes(digest[:8], "big") / 2**64
    return uniform < probability


def context_ids(row, probability, seed):
    ids = [row.previous_id, row.image_id, row.next_id]
    for i, side in [(0, "previous"), (2, "next")]:
        if missing_neighbor(row.image_id, side, probability, seed):
            ids[i] = row.image_id
    return ids


def neighbor_fallback_audit(rows, mode, probability, seed):
    """Count the actual input substitutions using the dataset's same masking rule."""
    natural, additional, final = 0, 0, 0
    for row in rows.itertuples(index=False):
        original = [row.previous_id, row.next_id]
        natural += sum(neighbor == row.image_id for neighbor in original)
        if mode == "context":
            chosen = context_ids(row, probability, seed)
            used = [chosen[0], chosen[2]]
            additional += sum(before != row.image_id and after == row.image_id
                              for before, after in zip(original, used))
            final += sum(neighbor == row.image_id for neighbor in used)
    positions = 2 * len(rows)
    return {"applicable_to_model_inputs": mode == "context", "split_slice_count": len(rows),
            "potential_neighbor_positions": positions,
            "natural_center_replication_positions": int(natural),
            "additional_valid_neighbor_replacements": int(additional) if mode == "context" else 0,
            "final_center_replication_positions": int(final) if mode == "context" else None,
            "final_fallback_rate": float(final / positions) if mode == "context" and positions else None,
            "note": "Rate concerns context neighbor inputs. Geometry availability is counted for every mode; "
                    "the intentional repeated-center control is not classified as missing-neighbor fallback."}


class SliceDataset:
    def __init__(self, whole, split, mode, size, augment=False, missing_probability=0.0, seed=2026):
        self.rows = whole[whole.split == split].reset_index(drop=True)
        self.paths = whole.set_index("image_id").path.to_dict()
        self.mode, self.size, self.augment = mode, size, augment
        self.missing_probability, self.seed = missing_probability, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        import torch
        row = self.rows.iloc[idx]
        ids = [row.image_id]
        if self.mode == "repeated":
            ids *= 3
        elif self.mode == "context":
            ids = context_ids(row, self.missing_probability, self.seed)
        image = torch.from_numpy(np.concatenate([read_windowed(self.paths[i], self.size) for i in ids])).float()
        if self.augment:
            from torchvision.transforms import functional as TF, InterpolationMode
            image = TF.affine(image, angle=random.uniform(-5, 5), translate=[0, 0],
                              scale=1.0, shear=[0.0, 0.0], interpolation=InterpolationMode.BILINEAR)
        repetitions = image.shape[0] // 3
        mean = torch.from_numpy(np.tile(MEAN, repetitions))[:, None, None]
        std = torch.from_numpy(np.tile(STD, repetitions))[:, None, None]
        return (image-mean)/std, torch.tensor(row[LABELS].to_numpy(dtype=np.float32))


def make_model(mode, pretrained=True):
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if mode in ["context", "repeated"]:
        original = model.conv1
        replacement = torch.nn.Conv2d(9, original.out_channels, original.kernel_size,
                                      original.stride, original.padding, bias=False)
        with torch.no_grad():
            replacement.weight.copy_(original.weight.repeat(1, 3, 1, 1) / 3.0)
        model.conv1 = replacement
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    return model


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(request):
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if request == "auto" else torch.device(request)


def train(args):
    import torch
    frame = read_manifest(args.manifest)
    train_rows, val_rows = frame[frame.split == "train"], frame[frame.split == "val"]
    if len(train_rows) == 0 or val_rows["any"].nunique() < 2:
        raise ValueError("Training is empty or validation lacks both any-bleed classes.")
    seed_everything(args.seed)
    device = get_device(args.device)
    train_data = SliceDataset(frame, "train", args.mode, args.size, augment=True)
    val_data = SliceDataset(frame, "val", args.mode, args.size)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                                               num_workers=0, generator=generator)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = make_model(args.mode, not args.random_init).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    out = new_directory(args.output)
    config = {k: v for k, v in vars(args).items() if k != "func"}
    config.update({"manifest_sha256": file_hash(args.manifest), "labels": LABELS, "windows": WINDOWS,
                   "normalization": "fixed ImageNet means and SDs per window triplet",
                   "train_prevalence": train_rows[LABELS].mean().to_dict(), "versions": versions(),
                   "parameter_count": sum(p.numel() for p in model.parameters()),
                   "primary_metric": "slice any-bleed average precision", "device_used": str(device)})
    write_json(out / "config.json", config)
    best, bad_epochs, history = -math.inf, 0, []
    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
        model.eval()
        predictions = []
        with torch.inference_mode():
            for images, _ in val_loader:
                predictions.append(torch.sigmoid(model(images.to(device))).cpu().numpy())
        ap = float(average_precision_score(val_rows["any"], np.concatenate(predictions)[:, 0]))
        history.append({"epoch": epoch, "training_bce": total_loss/seen, "validation_any_ap": ap})
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(json.dumps(history[-1]))
        if ap > best:
            best, bad_epochs = ap, 0
            torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch,
                        "validation_any_ap": ap}, out / "best.pt")
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            break
    print(f"Best validation AP {best:.6f}; checkpoint saved to {out / 'best.pt'}")


def predict(args):
    import torch
    if args.missing_neighbor_prob and args.split != "test":
        raise ValueError("Missing-neighbor stress is only allowed on the frozen test split.")
    output = Path(args.output)
    sidecar = Path(str(output) + ".json")
    if output.exists() or sidecar.exists():
        raise ValueError("Prediction files are immutable; choose a fresh output path.")
    frame = read_manifest(args.manifest)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["manifest_sha256"] != file_hash(args.manifest):
        raise ValueError("The manifest differs from the frozen training manifest.")
    if config["labels"] != LABELS:
        raise ValueError("Checkpoint label order mismatch.")
    if args.missing_neighbor_prob and config["mode"] != "context":
        raise ValueError("Neighbor stress applies only to the context model.")
    device = get_device(args.device)
    model = make_model(config["mode"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    data = SliceDataset(frame, args.split, config["mode"], config["size"],
                        missing_probability=args.missing_neighbor_prob, seed=args.stress_seed)
    if len(data) == 0:
        raise ValueError("Prediction split is empty.")
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    scores = []
    with torch.inference_mode():
        for images, _ in loader:
            scores.append(torch.sigmoid(model(images.to(device))).cpu().numpy())
    result = data.rows[["image_id", "patient_id", "study_id", "split"]].copy()
    for j, label in enumerate(LABELS):
        result["y_"+label] = data.rows[label].to_numpy()
        result["p_"+label] = np.concatenate(scores)[:, j]
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    write_json(sidecar, {"manifest_sha256": config["manifest_sha256"],
        "checkpoint_sha256": file_hash(args.checkpoint), "predictions_sha256": file_hash(output),
        "split": args.split, "mode": config["mode"], "seed": config["seed"],
        "missing_neighbor_probability": args.missing_neighbor_prob, "stress_seed": args.stress_seed,
        "neighbor_fallback_audit": neighbor_fallback_audit(data.rows, config["mode"],
            args.missing_neighbor_prob, args.stress_seed),
        "train_prevalence": config["train_prevalence"], "versions": versions()})
    print(f"Saved {len(result)} slice predictions to {output}")


def load_predictions(path, expected_split):
    frame = pd.read_csv(path, dtype={"image_id": str, "patient_id": str, "study_id": str})
    required = ["image_id", "patient_id", "study_id", "split"] + [p+c for c in LABELS for p in ["y_", "p_"]]
    if not set(required).issubset(frame) or len(frame) == 0 or frame[required].isna().any().any():
        raise ValueError("Incomplete prediction file.")
    if frame.image_id.duplicated().any() or not frame.split.eq(expected_split).all():
        raise ValueError("Duplicate predictions or incorrect split.")
    for c in LABELS:
        if not frame["y_"+c].isin([0, 1]).all() or not frame["p_"+c].between(0, 1).all():
            raise ValueError("Nonbinary targets or invalid probabilities.")
    sidecar = json.loads(Path(str(path)+".json").read_text())
    if sidecar["predictions_sha256"] != file_hash(path) or sidecar["split"] != expected_split:
        raise ValueError("Prediction provenance does not match file.")
    return frame, sidecar


def binary_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    q = np.clip(p.astype(float), 1e-7, 1-1e-7)
    both = len(np.unique(y)) == 2
    return {"n": len(y), "positives": int(y.sum()), "prevalence": float(y.mean()),
            "average_precision": float(average_precision_score(y, p)) if both else None,
            "auroc": float(roc_auc_score(y, p)) if both else None,
            "log_loss": float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
            "brier": float(np.mean((y-p)**2)),
            "ranking_metrics_defined": both}


def sensitivity_threshold(y, p, target):
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        return None
    positive = np.sort(p[y == 1])
    allowed_misses = math.floor((1-target)*len(positive)+1e-12)
    return float(positive[min(allowed_misses, len(positive)-1)])


def operating_metrics(y, p, threshold):
    y = np.asarray(y).astype(bool)
    support = {"total_cases": int(len(y)), "positive_cases": int(y.sum()),
               "negative_cases": int((~y).sum())}
    warnings = []
    if support["positive_cases"] < 30:
        warnings.append("Fewer than 30 positive cases; sensitivity and positive-derived thresholds "
                        "may be unstable. This is a descriptive warning, not an adequacy criterion.")
    if support["negative_cases"] < 30:
        warnings.append("Fewer than 30 negative cases; specificity may be unstable. "
                        "This is a descriptive warning, not an adequacy criterion.")
    common = {"support": support, "low_support_warnings": warnings}
    if threshold is None:
        return {**common, "threshold": None, "sensitivity": None, "specificity": None, "ppv": None}
    pred = np.asarray(p) >= threshold
    return {**common, "threshold": threshold, "sensitivity": float(pred[y].mean()) if y.any() else None,
            "specificity": float((~pred[~y]).mean()) if (~y).any() else None,
            "ppv": float(y[pred].mean()) if pred.any() else None}


def cluster_bootstrap_ap(frame, n_bootstrap, seed, other_scores=None):
    groups = [np.asarray(g.index, dtype=int) for _, g in frame.reset_index(drop=True).groupby("patient_id")]
    rng, estimates = np.random.default_rng(seed), []
    y, p = frame.y_any.to_numpy(), frame.p_any.to_numpy()
    if len(groups) < 2:
        return {"lower": None, "upper": None, "valid_resamples": 0, "attempted_resamples": n_bootstrap}
    for _ in range(n_bootstrap):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[idx])) < 2:
            continue
        score = float(average_precision_score(y[idx], p[idx]))
        if other_scores is not None:
            score -= float(average_precision_score(y[idx], np.asarray(other_scores)[idx]))
        estimates.append(score)
    low, high = np.quantile(estimates, [0.025, 0.975]).tolist() if estimates else [None, None]
    return {"lower": low, "upper": high, "valid_resamples": len(estimates),
            "attempted_resamples": n_bootstrap, "resampling_unit": "patient",
            "interpretation": "Percentile interval conditional on this fitted model and internal test cohort"}


def evaluate(args):
    test, meta = load_predictions(args.predictions, "test")
    cal, cal_meta = load_predictions(args.calibration_predictions, "cal")
    for key in ["manifest_sha256", "checkpoint_sha256"]:
        if meta[key] != cal_meta[key]:
            raise ValueError("Calibration and test must use the same checkpoint and manifest.")
    if cal_meta["missing_neighbor_probability"] != 0:
        raise ValueError("Calibration must use clean, unmodified inputs.")
    if set(test.patient_id) & set(cal.patient_id):
        raise ValueError("Patient overlap between calibration and test.")
    results = {}
    for label in LABELS:
        threshold = sensitivity_threshold(cal["y_"+label], cal["p_"+label], args.target_sensitivity)
        results[label] = {**binary_metrics(test["y_"+label], test["p_"+label]),
            "calibration_operating_point": operating_metrics(cal["y_"+label], cal["p_"+label], threshold),
            "test_operating_point": operating_metrics(test["y_"+label], test["p_"+label], threshold),
            "constant_training_prevalence_baseline": binary_metrics(test["y_"+label],
                np.repeat(meta["train_prevalence"][label], len(test)))}
    report = {"research_only": True, "unit_of_analysis": "slice", "patients": int(test.patient_id.nunique()),
              "primary": "any-bleed slice average precision", "metrics": results,
              "primary_ap_ci95": cluster_bootstrap_ap(test, args.bootstrap, args.seed),
              "calibration_target_sensitivity": args.target_sensitivity,
              "target_is_not_a_guarantee": True, "provenance": meta,
              "probability_hierarchy_violation_fraction": float((test.p_any.to_numpy() <
                  test[["p_"+c for c in LABELS[1:]]].max(axis=1).to_numpy()).mean())}
    if args.compare_predictions:
        other, other_meta = load_predictions(args.compare_predictions, "test")
        if meta["manifest_sha256"] != other_meta["manifest_sha256"] or set(test.image_id) != set(other.image_id):
            raise ValueError("Comparison must contain exactly the same frozen test cases.")
        other = other.set_index("image_id").loc[test.image_id].reset_index()
        if not np.array_equal(test[["patient_id"]+["y_"+c for c in LABELS]].to_numpy(),
                              other[["patient_id"]+["y_"+c for c in LABELS]].to_numpy()):
            raise ValueError("Comparison identities or labels disagree.")
        a, b = binary_metrics(test.y_any, test.p_any), binary_metrics(other.y_any, other.p_any)
        report["paired_comparison"] = {"direction": "this model minus comparison model",
            "ap_difference": a["average_precision"]-b["average_precision"] if a["average_precision"] is not None else None,
            "difference_ci95": cluster_bootstrap_ap(test, args.bootstrap, args.seed, other.p_any.to_numpy()),
            "comparison_provenance": other_meta}
    out = new_directory(args.output)
    write_json(out / "metrics.json", report)
    pd.DataFrame([{k: v for k, v in values.items() if not isinstance(v, dict)} | {"label": label}
                  for label, values in results.items()]).to_csv(out / "metrics.csv", index=False)
    print(json.dumps({"any_ap": results["any"]["average_precision"], "output": str(out)}))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare", help="Audit DICOM geometry and make one frozen patient split")
    q.add_argument("--labels", required=True)
    q.add_argument("--dicom-root", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--seed", type=int, default=2026)
    q.add_argument("--max-patients", type=int)
    q.add_argument("--max-gap-mm", type=float, default=10)
    q.add_argument("--gap-ratio", type=float, default=1.5)
    q.set_defaults(func=prepare)
    q = sub.add_parser("train", help="Train and select checkpoint using validation AP only")
    q.add_argument("--manifest", required=True)
    q.add_argument("--mode", choices=["single", "repeated", "context"], required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--seed", type=int, default=2026)
    q.add_argument("--epochs", type=int, default=15)
    q.add_argument("--patience", type=int, default=5)
    q.add_argument("--batch-size", type=int, default=16)
    q.add_argument("--size", type=int, default=224)
    q.add_argument("--lr", type=float, default=1e-4)
    q.add_argument("--weight-decay", type=float, default=1e-4)
    q.add_argument("--random-init", action="store_true", help="Do not download ImageNet weights")
    q.add_argument("--device", default="auto")
    q.set_defaults(func=train)
    q = sub.add_parser("predict", help="Write immutable predictions for a fixed split")
    q.add_argument("--manifest", required=True)
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--split", choices=["val", "cal", "test"], required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--batch-size", type=int, default=16)
    q.add_argument("--device", default="auto")
    q.add_argument("--missing-neighbor-prob", type=float, default=0)
    q.add_argument("--stress-seed", type=int, default=3107)
    q.set_defaults(func=predict)
    q = sub.add_parser("evaluate", help="Report held-out slice metrics and clustered uncertainty")
    q.add_argument("--predictions", required=True)
    q.add_argument("--calibration-predictions", required=True)
    q.add_argument("--compare-predictions")
    q.add_argument("--output", required=True)
    q.add_argument("--target-sensitivity", type=float, default=0.95)
    q.add_argument("--bootstrap", type=int, default=2000)
    q.add_argument("--seed", type=int, default=7719)
    q.set_defaults(func=evaluate)
    return p


def main():
    args = parser().parse_args()
    for name in ["epochs", "patience", "batch_size", "size", "bootstrap", "max_gap_mm", "gap_ratio"]:
        if hasattr(args, name) and getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if hasattr(args, "missing_neighbor_prob") and not 0 <= args.missing_neighbor_prob <= 1:
        raise ValueError("missing-neighbor-prob must be between zero and one")
    if hasattr(args, "target_sensitivity") and not 0 < args.target_sensitivity <= 1:
        raise ValueError("target-sensitivity must be in (0,1]")
    if getattr(args, "max_patients", None) is not None and args.max_patients <= 0:
        raise ValueError("max-patients must be positive")
    args.func(args)


if __name__ == "__main__":
    main()

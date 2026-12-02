# -*- coding: utf-8 -*-
"""Tests for NpzWindowDataset (one .npz file per image/mask window)."""

import albumentations as A
import numpy as np
import pandas as pd
import pytest
import torch
from albumentations.pytorch import ToTensorV2

from pytorch_segmentation_models_trainer.dataset_loader.npz_window_dataset import (
    NpzWindowDataset,
)


def _write(path, mask_value=1, size=8):
    rgb = np.full((3, size, size), 100, np.uint8)
    mask = np.full((size, size), mask_value, np.uint8)
    mask[0, 0] = 255
    np.savez(path, rgb=rgb, mask=mask)


@pytest.fixture
def index(tmp_path):
    _write(tmp_path / "w0.npz", 1)
    _write(tmp_path / "w1.npz", 3)
    idx = tmp_path / "idx.csv"
    pd.DataFrame({"mask_path": ["w0.npz", "w1.npz"]}).to_csv(idx, index=False)
    return idx, tmp_path


class TestNpzWindowDataset:
    def test_len_and_plain_tensors(self, index):
        idx, base = index
        ds = NpzWindowDataset(str(idx), mask_base_path=str(base))
        assert len(ds) == 2
        s = ds[0]
        assert s["image"].shape == (3, 8, 8) and s["image"].dtype == torch.float32
        assert torch.isclose(s["image"].max(), torch.tensor(100 / 255.0))
        assert s["mask"].dtype == torch.int64 and s["mask"][0, 0] == 255
        assert s["mask_path"].endswith("w0.npz") and s["row_off"] == 0 and s["col_off"] == 0

    def test_mask_class_mapping_merges_classes(self, index):
        idx, base = index
        ds = NpzWindowDataset(str(idx), mask_base_path=str(base), mask_class_mapping={3: 1})
        assert set(torch.unique(ds[1]["mask"]).tolist()) == {1, 255}
        assert set(np.unique(ds.load_mask(1)).tolist()) == {1, 255}

    def test_load_mask_without_mapping(self, index):
        idx, base = index
        ds = NpzWindowDataset(str(idx), mask_base_path=str(base))
        assert set(np.unique(ds.load_mask(1)).tolist()) == {3, 255}

    def test_augmentation_and_no_metadata(self, index):
        idx, base = index
        ds = NpzWindowDataset(
            str(idx),
            mask_base_path=str(base),
            augmentation_list=A.Compose([A.Normalize(), ToTensorV2()]),
            return_metadata=False,
        )
        s = ds[0]
        assert s["image"].shape == (3, 8, 8) and "mask_path" not in s

    def test_absolute_paths_and_parquet(self, tmp_path):
        _write(tmp_path / "a.npz", 2)
        idx = tmp_path / "idx.parquet"
        pd.DataFrame({"mask_path": [str(tmp_path / "a.npz")]}).to_parquet(idx)
        ds = NpzWindowDataset(str(idx), mask_base_path="/ignored")
        assert ds[0]["mask"][1, 1] == 2

    def test_missing_column_and_bad_index(self, index):
        idx, base = index
        with pytest.raises(ValueError, match="missing column"):
            NpzWindowDataset(str(idx), mask_path_key="nope")
        ds = NpzWindowDataset(str(idx), mask_base_path=str(base))
        with pytest.raises(IndexError):
            ds[5]
        with pytest.raises(IndexError):
            ds[-1]

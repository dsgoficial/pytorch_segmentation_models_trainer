# -*- coding: utf-8 -*-
"""
/***************************************************************************
 pytorch_segmentation_models_trainer
                              -------------------
        begin                : 2026-12-02
        copyright            : (C) 2026 by Philipe Borba - Cartographic Engineer
                                                            @ Brazilian Army
        email                : philipeborba at gmail dot com
 ***************************************************************************/
/***************************************************************************
 *                                                                         *
 *   This program is free software; you can redistribute it and/or modify  *
 *   it under the terms of the GNU General Public License as published by  *
 *   the Free Software Foundation; either version 2 of the License, or     *
 *   (at your option) any later version.                                   *
 *                                                                         *
 ****
"""

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pytorch_segmentation_models_trainer.dataset_loader.dataset import (
    load_augmentation_object,
)
from pytorch_segmentation_models_trainer.dataset_loader.mask_class_mapping import (
    build_mask_class_lut,
)


class NpzWindowDataset(Dataset):
    """Image/mask windows pre-extracted as one ``.npz`` file per window.

    Each file holds an image array (``image_key``, ``(C, H, W)``) and a mask
    (``mask_key``, ``(H, W)``, class indices, ``ignore_index`` for unlabeled
    pixels). Windows are listed in ``window_index_cache`` (CSV or Parquet) by
    the path of their ``.npz`` file in ``mask_path_key`` — the same column the
    few-shot tooling (episodes, ``AefCacheLoader``) keys on, so an episodes CSV
    can be injected as ``window_index_cache`` and external-embedding caches
    named ``<window id>.npz`` match ``Path(mask_path).stem``.

    Output matches ``MBTilesMaskWindowedDataset``: ``image``/``mask`` tensors
    and, with ``return_metadata``, ``mask_path``/``row_off``/``col_off``
    (offsets are always 0: each file is a whole window).

    Args:
        window_index_cache: CSV/Parquet with one row per window.
        mask_path_key: Column with the ``.npz`` path.
        mask_base_path: Prefix for relative paths in ``mask_path_key``.
        image_key: Array name of the image inside each file.
        mask_key: Array name of the mask inside each file.
        augmentation_list: Optional Albumentations pipeline (HWC image).
        mask_class_mapping: Optional ``{source: target}`` remapping applied to
            the mask before augmentations (e.g. merging classes into a mother).
        image_dtype_norm: Divisor for the image when no augmentation is given
            (255 for ``uint8``).
        return_metadata: Include ``mask_path``/``row_off``/``col_off``.
    """

    def __init__(
        self,
        window_index_cache: str,
        mask_path_key: str = "mask_path",
        mask_base_path: Optional[str] = None,
        image_key: str = "rgb",
        mask_key: str = "mask",
        augmentation_list=None,
        mask_class_mapping: Optional[Dict[int, int]] = None,
        image_dtype_norm: float = 255.0,
        return_metadata: bool = True,
        **_ignored: Any,
    ) -> None:
        path = Path(window_index_cache)
        df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
        if mask_path_key not in df.columns:
            raise ValueError(f"window_index_cache missing column '{mask_path_key}'.")
        base = Path(mask_base_path) if mask_base_path else None
        self.paths = [
            (base / p) if base is not None and not Path(p).is_absolute() else Path(p)
            for p in df[mask_path_key].astype(str)
        ]
        self.image_key = image_key
        self.mask_key = mask_key
        self.lut = build_mask_class_lut(mask_class_mapping)
        self.transform = None if augmentation_list is None else load_augmentation_object(augmentation_list)
        self.image_dtype_norm = image_dtype_norm
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return len(self.paths)

    def load_mask(self, idx: int) -> np.ndarray:
        """Mask of window ``idx`` after ``mask_class_mapping``."""
        with np.load(self.paths[idx]) as z:
            mask = np.asarray(z[self.mask_key])
        return self.lut[mask] if self.lut is not None else mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds for size {len(self)}.")
        with np.load(self.paths[idx]) as z:
            image = np.asarray(z[self.image_key])
            mask = np.asarray(z[self.mask_key])
        if self.lut is not None:
            mask = self.lut[mask]
        if self.transform is not None:
            t = self.transform(image=np.transpose(image, (1, 2, 0)), mask=mask)
            sample = {"image": t["image"], "mask": t["mask"]}
        else:
            sample = {
                "image": torch.from_numpy(image.astype(np.float32) / self.image_dtype_norm),
                "mask": torch.from_numpy(mask.astype(np.int64)),
            }
        if self.return_metadata:
            sample.update({"mask_path": str(self.paths[idx]), "row_off": 0, "col_off": 0})
        return sample

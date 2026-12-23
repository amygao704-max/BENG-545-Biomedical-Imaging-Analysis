from pathlib import Path

import nibabel
import numpy as np
import torch
from torch.nn import functional as F


class BRATSDataset(torch.utils.data.Dataset):
    def __init__(self, directory, test_flag=True, image_size=224):
        self.directory = Path(directory).expanduser()
        self.test_flag = test_flag
        self.image_size = image_size
        self.seqtypes = ["t1", "t1ce", "t2", "flair"]
        if not test_flag:
            self.seqtypes.append("seg")
        slices = {}
        for path in sorted(self.directory.rglob("*.nii.gz")):
            stem = path.name[:-7]
            fields = stem.split("_")
            modality = fields[3] if len(fields) > 3 else stem
            if modality not in self.seqtypes:
                continue
            files = slices.setdefault(path.parent, {})
            if modality in files:
                raise ValueError(f"{path.parent}: duplicate {modality} files")
            files[modality] = path
        if not slices:
            raise ValueError(f"No BraTS slices found under {self.directory}")
        self.database = []
        for folder, files in slices.items():
            missing = set(self.seqtypes) - files.keys()
            if missing:
                raise ValueError(f"{folder}: missing modalities {', '.join(sorted(missing))}")
            self.database.append((folder, files))

    def __getitem__(self, index):
        folder, files = self.database[index]
        arrays = [
            nibabel.load(files[modality]).get_fdata(dtype=np.float32)
            for modality in self.seqtypes
        ]
        height, width = arrays[0].shape if arrays[0].ndim == 2 else (0, 0)
        if not height or not width or any(a.shape != (height, width) for a in arrays):
            raise ValueError(f"{folder}: modalities must be matching 2D slices")
        data = torch.from_numpy(np.stack(arrays))
        size = self.image_size
        top = max(0, (height - size) // 2)
        left = max(0, (width - size) // 2)
        data = data[:, top:top + size, left:left + size]
        pad_h = max(0, size - height)
        pad_w = max(0, size - width)
        data = F.pad(data, (pad_w // 2, pad_w - pad_w // 2,
                            pad_h // 2, pad_h - pad_h // 2))
        if self.test_flag:
            return data, str(folder.relative_to(self.directory))
        return data[:-1], (data[-1:] > 0).float()

    def __len__(self):
        return len(self.database)

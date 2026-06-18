import os
import numpy as np
import torch
from torch.utils.data import Dataset


class LidarDataset2(Dataset):
    """
    Dataset para nubes de puntos 3D en formato .npy, organizadas por carpetas de clase.
    Soporta augmentations online.
    """

    def __init__(self, npy_dir, num_points=4096, augmentations=None, classes=None):
        self.npy_dir = npy_dir
        self.num_points = num_points
        self.augmentations = augmentations

        self.files = []
        self.labels = []

        # Crear clases automáticamente si no se pasan
        if classes is None:
            self.classes = sorted([
                d for d in os.listdir(npy_dir)
                if os.path.isdir(os.path.join(npy_dir, d))
            ])
        else:
            self.classes = classes

        self.class2id = {c: i for i, c in enumerate(self.classes)}

        for class_name in self.classes:
            class_path = os.path.join(npy_dir, class_name)
            if not os.path.isdir(class_path):
                continue
            for f in os.listdir(class_path):
                if f.endswith(".npy"):
                    self.files.append(os.path.join(class_path, f))
                    self.labels.append(class_name)

        if len(self.files) == 0:
            raise ValueError(f"No se encontraron archivos .npy en {npy_dir}")

        print("Clases cargadas:", self.classes)
        print("Número total de muestras:", len(self.files))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        npy_path = self.files[idx]
        points = np.load(npy_path)  # (N,3)

        # Subsample aleatorio seguro
        N = points.shape[0]
        if N >= self.num_points:
            choice = np.random.choice(N, self.num_points, replace=False)
        else:
            choice = np.random.choice(N, self.num_points, replace=True)
        points = points[choice, :]

        # Aplicar augmentations online
        if self.augmentations is not None:
            for aug_name, aug_info in self.augmentations.items():
                if np.random.rand() < aug_info['prob']:
                    func = aug_info['func']
                    params = aug_info.get('params', {})
                    points = func(points, **params)

        # Protección por si points quedó vacío por alguna augmentation
        if points.shape[0] == 0:
            points = np.random.rand(self.num_points, 3).astype(np.float32)

        label_name = self.labels[idx]
        label_id = self.class2id[label_name]

        return torch.from_numpy(points).float(), label_id


# ----------------------------
# Wrappers para augmentations
# ----------------------------

def jitter_online(points, sigma=0.003, clip=0.01):
    noise = np.random.normal(0.0, sigma, points.shape)
    noise = np.clip(noise, -clip, clip)
    return points + noise


def apply_3d_cutout_online(points, cutout_ratio=0.35, voxel_size=0.00005):
    num_points = points.shape[0]
    num_cut = int(num_points * cutout_ratio)
    if num_cut == 0:
        return points
    mask = np.ones(num_points, dtype=bool)
    cut_indices = np.random.choice(num_points, num_cut, replace=False)
    mask[cut_indices] = False
    points_cut = points[mask]
    # rellenar hasta num_points
    if points_cut.shape[0] < num_points:
        choice = np.random.choice(
            points_cut.shape[0], num_points - points_cut.shape[0], replace=True)
        points_cut = np.vstack([points_cut, points_cut[choice]])
    return points_cut

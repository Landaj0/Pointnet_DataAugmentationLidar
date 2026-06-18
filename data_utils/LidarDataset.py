import os
import numpy as np
import torch
from torch.utils.data import Dataset


class LidarDataset(Dataset):
    """
    Dataset para nubes de puntos 3D en formato .npy, organizadas por carpetas de clase.
    """

    def __init__(self, npy_dir, num_points=4096, transform=None, classes=None):
        self.npy_dir = npy_dir
        self.num_points = num_points
        self.transform = transform

        self.files = []   # Paths completos de archivos
        self.labels = []  # Nombre de clase de cada archivo

        # ------------------------
        # Si no pasan clases → se crean automáticamente (TRAIN)
        # Si pasan clases → se reutilizan (TEST)
        # ------------------------
        if classes is None:
            self.classes = sorted([
                d for d in os.listdir(npy_dir)
                if os.path.isdir(os.path.join(npy_dir, d))
            ])
        else:
            self.classes = classes

        # Mapping clase → ID fijo
        self.class2id = {c: i for i, c in enumerate(self.classes)}

        # ------------------------
        # Recorrer carpetas
        # ------------------------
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
        points = np.load(npy_path)  # shape: (N,3)

        # Subsample aleatorio
        N = points.shape[0]
        if N >= self.num_points:
            choice = np.random.choice(N, self.num_points, replace=False)
        else:
            choice = np.random.choice(N, self.num_points, replace=True)

        sampled_points = points[choice, :]

        if self.transform:
            sampled_points = self.transform(sampled_points)

        label_name = self.labels[idx]
        label_id = self.class2id[label_name]

        return torch.from_numpy(sampled_points).float(), label_id

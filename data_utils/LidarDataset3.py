import os
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors


class LidarDataset3(Dataset):
    def __init__(self, npy_dir, num_points=4096, transform=None, classes=None, aug_probs=None):
        self.npy_dir = npy_dir
        self.num_points = num_points
        self.transform = transform
        self.aug_probs = aug_probs if aug_probs is not None else {}

        if classes is None:
            self.classes = sorted([d for d in os.listdir(
                npy_dir) if os.path.isdir(os.path.join(npy_dir, d))])
        else:
            self.classes = classes

        self.class2id = {c: i for i, c in enumerate(self.classes)}
        self.files = []
        self.labels = []

        self.class_counts = {c: 0 for c in self.classes}

        for class_name in self.classes:
            class_path = os.path.join(npy_dir, class_name)
            if not os.path.isdir(class_path):
                continue
            for f in os.listdir(class_path):
                if f.endswith(".npy"):
                    self.files.append(os.path.join(class_path, f))
                    self.labels.append(class_name)
                    self.class_counts[class_name] += 1

    # --- FUNCIÓN CRÍTICA PARA TFG: Normalización ---
    def pc_normalize(self, pc):
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
        if m < 1e-6:
            m = 1.0  # Evitar división por cero
        pc = pc / m
        return pc

    def apply_jitter(self, points):
        sigma, clip = 0.005, 0.014
        noise = np.random.normal(0.0, sigma, points.shape)
        noise = np.clip(noise, -clip, clip)
        return points + noise

    def apply_upsampling(self, points):
        radius, min_neighbors, k_upsample = 0.05, 16, 3
        nbrs = NearestNeighbors(radius=radius).fit(points)
        neighbors = nbrs.radius_neighbors(points, return_distance=False)
        mask = np.array([len(n) >= min_neighbors for n in neighbors])

        points_clean = points[mask]
        if len(points_clean) < 10:
            return points

        nbrs_knn = NearestNeighbors(
            n_neighbors=k_upsample + 1).fit(points_clean)
        _, indices = nbrs_knn.kneighbors(points_clean)

        # --- VERSIÓN VECTORIZADA (MUCHO MÁS RÁPIDA) ---
        neighbor_points = points_clean[indices[:, 1:]]
        current_points = np.expand_dims(points_clean, axis=1)
        mid_points = 0.5 * (current_points + neighbor_points)
        mid_points = mid_points.reshape(-1, 3)

        return np.vstack([points_clean, mid_points])

    def apply_scale(self, points, scale_low=0.8, scale_high=1.2):
        scale = np.random.uniform(scale_low, scale_high)
        return points * scale

    def apply_cutout(self, points, cutout_ratio=0.2):

        # Calcular dimensiones de la nube
        max_p = np.max(points, axis=0)
        min_p = np.min(points, axis=0)
        sizes = max_p - min_p

        # Tamaño del bloque a eliminar
        cutout_size = sizes * cutout_ratio

        # Elegir un punto central aleatorio de la propia nube
        center = points[np.random.randint(len(points))]

        lower_limit = center - cutout_size / 2
        upper_limit = center + cutout_size / 2

        # Crear máscara: puntos que están FUERA del cubo
        mask = ~(
            (points[:, 0] >= lower_limit[0]) & (points[:, 0] <= upper_limit[0]) &
            (points[:, 1] >= lower_limit[1]) & (points[:, 1] <= upper_limit[1]) &
            (points[:, 2] >= lower_limit[2]) & (points[:, 2] <= upper_limit[2])
        )

        points_after = points[mask]

        # Si por error borramos casi toda la nube, devolvemos la original
        if len(points_after) < 100:
            return points

        return points_after

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        points = np.load(self.files[idx])

        # 1. Normalizar SIEMPRE (antes de cualquier aumento)
        points = self.pc_normalize(points)

        # 2. Augmentation: Scaling
        if self.aug_probs.get('scale', 0.0) > 0:
            if np.random.rand() < self.aug_probs['scale']:
                points = self.apply_scale(points)

        # 3. Augmentation Up-sampling
        if self.aug_probs.get('upsample', 0.0) > 0:
            if np.random.rand() < self.aug_probs['upsample']:
                points = self.apply_upsampling(points)

        # 4. Augmentation: Cutout
        if self.aug_probs.get('cutout', 0.0) > 0:
            if np.random.rand() < self.aug_probs['cutout']:
                # Puedes ajustar el cutout_ratio aquí (ej. 0.2 o 0.3)
                points = self.apply_cutout(points, cutout_ratio=0.25)

        # 5. Subsampling fijo
        N = points.shape[0]
        if N >= self.num_points:
            choice = np.random.choice(N, self.num_points, replace=False)
        else:
            choice = np.random.choice(N, self.num_points, replace=True)
        sampled_points = points[choice, :]

        # 6. Augmentation Jitter
        if self.aug_probs.get('jitter', 0.0) > 0:
            if np.random.rand() < self.aug_probs['jitter']:
                sampled_points = self.apply_jitter(sampled_points)

        if self.transform:
            sampled_points = self.transform(sampled_points)

        label_id = self.class2id[self.labels[idx]]

        # --- NUEVO: Extraemos el nombre del archivo limpio ---
        nombre_archivo = os.path.basename(self.files[idx])

        # Ahora devolvemos 3 elementos: puntos, etiqueta, y nombre del archivo
        return torch.from_numpy(sampled_points).float(), label_id, nombre_archivo

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors


class LidarDataset4(Dataset):
    def __init__(self, npy_dir, num_points=4096, transform=None, classes=None, aug_probs=None,
                 adaptive_augmentation=True,
                 small_thr=8,
                 medium_thr=20,
                 aug_small=0.6,
                 aug_medium=0.4,
                 aug_large=0.2):

        self.npy_dir = npy_dir
        self.num_points = num_points
        self.transform = transform
        self.aug_probs = aug_probs if aug_probs is not None else {}

        self.adaptive_augmentation = adaptive_augmentation

        # Umbrales
        self.small_thr = small_thr
        self.medium_thr = medium_thr

        # Probabilidades por tipo de clase
        self.aug_small = aug_small
        self.aug_medium = aug_medium
        self.aug_large = aug_large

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

        # --- ASIGNACIÓN DE PROBABILIDAD POR CLASE ---
        self.class_aug_prob = {}

        for cls, count in self.class_counts.items():
            if count <= self.small_thr:
                self.class_aug_prob[cls] = self.aug_small
            elif count <= self.medium_thr:
                self.class_aug_prob[cls] = self.aug_medium
            else:
                self.class_aug_prob[cls] = self.aug_large

    def pc_normalize(self, pc):
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
        if m < 1e-6:
            m = 1.0
        pc = pc / m
        return pc

    def apply_jitter(self, points):
        sigma, clip = 0.003, 0.01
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

        neighbor_points = points_clean[indices[:, 1:]]
        current_points = np.expand_dims(points_clean, axis=1)
        mid_points = 0.5 * (current_points + neighbor_points)
        mid_points = mid_points.reshape(-1, 3)

        return np.vstack([points_clean, mid_points])

    def apply_scale(self, points, scale_low=0.8, scale_high=1.2):
        scale = np.random.uniform(scale_low, scale_high)
        return points * scale

    def apply_cutout(self, points, cutout_ratio=0.2):
        max_p = np.max(points, axis=0)
        min_p = np.min(points, axis=0)
        sizes = max_p - min_p

        cutout_size = sizes * cutout_ratio
        center = points[np.random.randint(len(points))]

        lower_limit = center - cutout_size / 2
        upper_limit = center + cutout_size / 2

        mask = ~(
            (points[:, 0] >= lower_limit[0]) & (points[:, 0] <= upper_limit[0]) &
            (points[:, 1] >= lower_limit[1]) & (points[:, 1] <= upper_limit[1]) &
            (points[:, 2] >= lower_limit[2]) & (points[:, 2] <= upper_limit[2])
        )

        points_after = points[mask]

        if len(points_after) < 100:
            return points

        return points_after

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        points = np.load(self.files[idx])
        label_name = self.labels[idx]

        if self.adaptive_augmentation:
            class_prob = self.class_aug_prob[label_name]
        else:
            class_prob = 1.0

        points = self.pc_normalize(points)

        # SCALE
        if self.aug_probs.get('scale', 0.0) > 0:
            prob = self.aug_probs['scale'] * class_prob
            if np.random.rand() < prob:
                points = self.apply_scale(points)

        # UPSAMPLE
        if self.aug_probs.get('upsample', 0.0) > 0:
            prob = self.aug_probs['upsample'] * class_prob
            if np.random.rand() < prob:
                points = self.apply_upsampling(points)

        # CUTOUT
        if self.aug_probs.get('cutout', 0.0) > 0:
            prob = self.aug_probs['cutout'] * class_prob
            if np.random.rand() < prob:
                points = self.apply_cutout(points, cutout_ratio=0.25)

        # SUBSAMPLING
        N = points.shape[0]
        if N >= self.num_points:
            choice = np.random.choice(N, self.num_points, replace=False)
        else:
            choice = np.random.choice(N, self.num_points, replace=True)

        sampled_points = points[choice, :]

        # JITTER
        if self.aug_probs.get('jitter', 0.0) > 0:
            prob = self.aug_probs['jitter'] * class_prob
            if np.random.rand() < prob:
                sampled_points = self.apply_jitter(sampled_points)

        if self.transform:
            sampled_points = self.transform(sampled_points)

        label_id = self.class2id[label_name]
        return torch.from_numpy(sampled_points).float(), label_id

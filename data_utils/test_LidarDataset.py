import torch
from LidarDataset import LidarDataset

# Ruta a tus .npy
data_path = r"C:\Universidad\TFG\PruebasEnPython\data_npy\train"

# Crear dataset
dataset = LidarDataset(npy_dir=data_path, num_points=4096)

print(f"Total de nubes: {len(dataset)}")
print(f"Clases detectadas: {dataset.classes}")

# Probar un ejemplo
points, label = dataset[0]
print(f"Shape de puntos: {points.shape}")  # Debe ser (4096, 3)
print(f"Label id: {label}")
print(f"Primeros 5 puntos:\n{points[:5]}")

"""
PyTorch Dataset and DataLoader for Astronomical Density Maps.

Handles loading of 2D projected mass surface density maps and 3D volume density data,
along with astronomical metadata (e.g., magnetic field strength) for conditioning.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from typing import Optional, Tuple, List, Dict, Any
import json


class AstroDensityDataset(Dataset):
    """
    Dataset for astronomical density maps with metadata conditioning.
    
    Loads 2D projected mass surface density maps (input) and 3D volume density
    (target), along with astronomical metadata for conditioning.
    
    Expected data structure:
    ```
    data_dir/
    ├── train/
    │   ├── density_maps_2d.npy  # [N, H, W] or [N, 1, H, W]
    │   ├── density_maps_3d.npy  # [N, D, H, W] or [N, 1, D, H, W]
    │   └── metadata.json        # List of dicts with keys like "magnetic_field_strength"
    └── test/
        └── (same structure)
    ```
    
    Args:
        data_dir: Root directory containing train/test subdirectories
        split: Dataset split - "train" or "test"
        img_size: Target image size (H, W) for resizing
        normalize: Whether to normalize data to [-1, 1]
        condition_features: List of metadata keys to use as conditioning
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        img_size: Tuple[int, int] = (64, 64),
        normalize: bool = True,
        condition_features: List[str] = ["magnetic_field_strength"]
    ):
        self.data_dir = data_dir
        self.split = split
        self.img_size = img_size
        self.normalize = normalize
        self.condition_features = condition_features
        
        # Load data
        self._load_data()
        
    def _load_data(self):
        """Load density maps and metadata from disk."""
        split_dir = os.path.join(self.data_dir, self.split)
        
        # Try to load numpy files
        density_2d_path = os.path.join(split_dir, "density_maps_2d.npy")
        density_3d_path = os.path.join(split_dir, "density_maps_3d.npy")
        metadata_path = os.path.join(split_dir, "metadata.json")
        
        # Check if files exist, otherwise create synthetic data for testing
        if os.path.exists(density_2d_path):
            self.density_2d = np.load(density_2d_path)
            self.density_3d = np.load(density_3d_path) if os.path.exists(density_3d_path) else None
            
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
            else:
                self.metadata = None
        else:
            # Create synthetic data for testing
            print(f"Warning: Data files not found in {split_dir}. Creating synthetic data for testing.")
            self._create_synthetic_data()
            
        # Ensure correct shape [N, C, H, W]
        if self.density_2d.ndim == 3:
            self.density_2d = np.expand_dims(self.density_2d, axis=1)
            
        if self.density_3d is not None and self.density_3d.ndim == 3:
            self.density_3d = np.expand_dims(self.density_3d, axis=1)
            
        # Get dataset length
        self.length = len(self.density_2d)
        
    def _create_synthetic_data(self, num_samples: int = 1000):
        """Create synthetic astronomical density maps for testing."""
        H, W = self.img_size
        
        # Generate synthetic 2D surface density maps (gaussian clouds)
        self.density_2d = np.zeros((num_samples, H, W), dtype=np.float32)
        for i in range(num_samples):
            # Create multiple gaussian clouds
            num_clouds = np.random.randint(3, 8)
            for _ in range(num_clouds):
                cx, cy = np.random.randint(0, W), np.random.randint(0, H)
                sigma = np.random.uniform(3, 10)
                amplitude = np.random.uniform(0.5, 2.0)
                
                y, x = np.ogrid[:H, :W]
                gaussian = amplitude * np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
                self.density_2d[i] += gaussian
                
        # Generate synthetic 3D volume density (similar structure)
        self.density_3d = np.zeros((num_samples, H, W), dtype=np.float32)
        for i in range(num_samples):
            # Add some noise to make 3D different from 2D
            self.density_3d[i] = self.density_2d[i] * np.random.uniform(0.8, 1.2) + np.random.normal(0, 0.1, (H, W))
            
        # Generate synthetic metadata
        self.metadata = []
        for i in range(num_samples):
            self.metadata.append({
                "magnetic_field_strength": float(np.random.uniform(1.0, 50.0)),  # microgauss
                "temperature": float(np.random.uniform(10.0, 100.0)),  # Kelvin
                "density": float(np.random.uniform(100.0, 10000.0))  # particles/cm^3
            })
            
    def __len__(self) -> int:
        return self.length
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single data sample.
        
        Returns:
            dict with keys:
                - 'x_0': Clean 2D density map [1, H, W]
                - 'target': 3D volume density [1, H, W] (or None)
                - 'condition': Conditioning features [condition_dim]
        """
        # Get 2D density map
        x_0 = torch.from_numpy(self.density_2d[idx].copy()).float()
        
        # Normalize to [-1, 1] if requested
        if self.normalize:
            x_0 = x_0 * 2 - 1
            
        # Get 3D target if available
        target = None
        if self.density_3d is not None:
            target = torch.from_numpy(self.density_3d[idx].copy()).float()
            if self.normalize:
                target = target * 2 - 1
                
        # Get conditioning features
        condition = None
        if self.metadata is not None:
            condition_values = []
            for feature in self.condition_features:
                if feature in self.metadata[idx]:
                    condition_values.append(self.metadata[idx][feature])
                else:
                    condition_values.append(0.0)
            condition = torch.tensor(condition_values, dtype=torch.float32)
            
        return {
            'x_0': x_0,
            'target': target,
            'condition': condition
        }


def create_dataloader(
    data_dir: str,
    split: str = "train",
    batch_size: int = 4,
    num_workers: int = 2,
    img_size: Tuple[int, int] = (64, 64),
    condition_features: List[str] = ["magnetic_field_strength"],
    distributed: bool = False
) -> DataLoader:
    """
    Create a DataLoader for the astronomical density dataset.
    
    Args:
        data_dir: Root directory containing data
        split: Dataset split ("train" or "test")
        batch_size: Batch size per process
        num_workers: Number of data loading workers
        img_size: Target image size (H, W)
        condition_features: List of metadata keys for conditioning
        distributed: Whether using distributed training
        
    Returns:
        dataloader: PyTorch DataLoader
    """
    dataset = AstroDensityDataset(
        data_dir=data_dir,
        split=split,
        img_size=img_size,
        condition_features=condition_features
    )
    
    sampler = None
    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(dataset, shuffle=(split == "train"))
        
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None and split == "train"),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train")
    )
    
    return dataloader

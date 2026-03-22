"""
Conditional DDPM for Astronomical Image Denoising.

This package implements a Conditional Denoising Diffusion Probabilistic Model (DDPM)
for denoising 2D projected mass surface density maps of giant molecular clouds
and inferring 3D volume density.
"""

__version__ = "1.0.0"
__author__ = "AstroML Team"

from src.model import ConditionalUNet
from src.diffusion import DiffusionProcess, get_timestep_embedding
from src.dataset import AstroDensityDataset, create_dataloader

__all__ = [
    'ConditionalUNet',
    'DiffusionProcess',
    'get_timestep_embedding',
    'AstroDensityDataset',
    'create_dataloader',
]

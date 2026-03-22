"""
Inference Script for Conditional DDPM.

Generates denoised 2D mass surface density maps and infers 3D volume density
using the trained conditional diffusion model.
"""

import torch
import torch.nn as nn
import numpy as np
import argparse
import os
import sys
import yaml
from pathlib import Path
from typing import Optional, Tuple, List
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import ConditionalUNet
from src.diffusion import DiffusionProcess


def load_model(
    checkpoint_path: str,
    device: torch.device,
    **model_kwargs
) -> Tuple[ConditionalUNet, DiffusionProcess]:
    """
    Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on
        **model_kwargs: Additional model arguments
        
    Returns:
        model: Loaded ConditionalUNet
        diffusion: DiffusionProcess with loaded config
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model
    model = ConditionalUNet(**model_kwargs).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create diffusion process (use default config, can be overridden)
    diffusion = DiffusionProcess(
        num_timesteps=model_kwargs.get('num_timesteps', 1000),
        schedule=model_kwargs.get('schedule', 'cosine'),
        device=device
    )
    
    return model, diffusion


def denoise_image(
    model: ConditionalUNet,
    diffusion: DiffusionProcess,
    noisy_image: torch.Tensor,
    condition: Optional[torch.Tensor] = None,
    num_inference_steps: int = 1000,
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """
    Denoise a single image using the reverse diffusion process.
    
    Args:
        model: Trained UNet model
        diffusion: Diffusion process
        noisy_image: Noisy input image [1, C, H, W]
        condition: Optional conditioning metadata [1, condition_dim]
        num_inference_steps: Number of denoising steps
        device: Computation device
        
    Returns:
        denoised_image: Denoised output [1, C, H, W]
    """
    model.eval()
    
    with torch.no_grad():
        # Move to device
        x = noisy_image.to(device)
        if condition is not None:
            condition = condition.to(device)
            
        # Use all timesteps or specified number
        num_steps = num_inference_steps or diffusion.num_timesteps
        timesteps = torch.linspace(diffusion.num_timesteps - 1, 0, num_steps, dtype=torch.long, device=device)
        
        # Iteratively denoise
        for i, t in enumerate(tqdm(timesteps, desc="Denoising")):
            t_batch = torch.full((x.shape[0],), t, device=device, dtype=torch.long)
            x = diffusion.p_sample(model, x, t_batch, condition)
            
    return x


def generate_samples(
    model: ConditionalUNet,
    diffusion: DiffusionProcess,
    num_samples: int,
    image_size: Tuple[int, int, int],
    condition: Optional[torch.Tensor] = None,
    num_inference_steps: int = 1000,
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """
    Generate new samples from the model using the full reverse diffusion process.
    
    Args:
        model: Trained UNet model
        diffusion: Diffusion process
        num_samples: Number of samples to generate
        image_size: Shape of output images (C, H, W)
        condition: Optional conditioning metadata [num_samples, condition_dim]
        num_inference_steps: Number of denoising steps
        device: Computation device
        
    Returns:
        samples: Generated clean samples [num_samples, C, H, W]
    """
    model.eval()
    
    # Start from pure noise
    shape = (num_samples,) + image_size
    
    with torch.no_grad():
        samples = diffusion.p_sample_loop(
            model, shape, condition, num_inference_steps
        )
        
    return samples


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Inference for Conditional DDPM')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default=None, help='Path to model config')
    
    # Input arguments
    parser.add_argument('--input', type=str, default=None, help='Path to input noisy image (.npy)')
    parser.add_argument('--input_dir', type=str, default=None, help='Directory of input images')
    parser.add_argument('--output', type=str, default='output.npy', help='Path to save output')
    parser.add_argument('--output_dir', type=str, default='./results', help='Directory to save outputs')
    
    # Conditioning arguments
    parser.add_argument('--magnetic_field', type=float, default=None, help='Magnetic field strength (microgauss)')
    parser.add_argument('--temperature', type=float, default=None, help='Temperature (Kelvin)')
    parser.add_argument('--density', type=float, default=None, help='Density (particles/cm^3)')
    
    # Generation arguments
    parser.add_argument('--num_samples', type=int, default=1, help='Number of samples to generate')
    parser.add_argument('--num_inference_steps', type=int, default=1000, help='Number of denoising steps')
    parser.add_argument('--image_size', type=int, nargs=3, default=[1, 64, 64], help='Image size (C, H, W)')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for batch inference')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config if provided
    model_kwargs = {
        'in_channels': args.image_size[0],
        'out_channels': args.image_size[0],
        'base_channels': 64,
        'channel_multiples': [1, 2, 4, 8],
        'num_res_blocks': 2,
        'dropout': 0.1,
        'condition_dim': len(args.condition_features) if hasattr(args, 'condition_features') else 1,
        'condition_emb_dim': 64,
        'num_timesteps': args.num_inference_steps,
        'schedule': 'cosine'
    }
    
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
            model_kwargs.update(config.get('model', {}))
            
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model, diffusion = load_model(args.checkpoint, device, **model_kwargs)
    
    # Prepare conditioning
    condition = None
    if args.magnetic_field is not None:
        condition = torch.tensor([[args.magnetic_field]], dtype=torch.float32)
        
    # Inference mode
    if args.input:
        # Single image denoising
        print(f"Denoising image from {args.input}...")
        noisy_image = torch.from_numpy(np.load(args.input)).float()
        if noisy_image.dim() == 2:
            noisy_image = noisy_image.unsqueeze(0).unsqueeze(0)
        elif noisy_image.dim() == 3:
            noisy_image = noisy_image.unsqueeze(0)
            
        denoised = denoise_image(
            model, diffusion, noisy_image, condition,
            args.num_inference_steps, device
        )
        
        # Save output
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        np.save(args.output, denoised.cpu().numpy())
        print(f"Saved denoised image to {args.output}")
        
    elif args.input_dir:
        # Batch inference
        print(f"Processing images from {args.input_dir}...")
        os.makedirs(args.output_dir, exist_ok=True)
        
        input_files = list(Path(args.input_dir).glob('*.npy'))
        for i in range(0, len(input_files), args.batch_size):
            batch_files = input_files[i:i+args.batch_size]
            batch_images = []
            
            for f in batch_files:
                img = torch.from_numpy(np.load(f)).float()
                if img.dim() == 2:
                    img = img.unsqueeze(0).unsqueeze(0)
                elif img.dim() == 3:
                    img = img.unsqueeze(0)
                batch_images.append(img)
                
            batch = torch.cat(batch_images, dim=0).to(device)
            
            # Expand condition to batch size
            batch_condition = condition.expand(batch.shape[0], -1) if condition is not None else None
            
            denoised = denoise_image(
                model, diffusion, batch, batch_condition,
                args.num_inference_steps, device
            )
            
            # Save outputs
            for j, f in enumerate(batch_files):
                output_path = os.path.join(args.output_dir, f.name)
                np.save(output_path, denoised[j].cpu().numpy())
                
        print(f"Saved denoised images to {args.output_dir}")
        
    else:
        # Generate new samples
        print(f"Generating {args.num_samples} samples...")
        
        # Expand condition to num_samples
        sample_condition = condition.expand(args.num_samples, -1) if condition is not None else None
        
        samples = generate_samples(
            model, diffusion, args.num_samples,
            tuple(args.image_size), sample_condition,
            args.num_inference_steps, device
        )
        
        # Save samples
        os.makedirs(args.output_dir, exist_ok=True)
        output_path = os.path.join(args.output_dir, 'generated_samples.npy')
        np.save(output_path, samples.cpu().numpy())
        print(f"Saved generated samples to {output_path}")


if __name__ == "__main__":
    main()

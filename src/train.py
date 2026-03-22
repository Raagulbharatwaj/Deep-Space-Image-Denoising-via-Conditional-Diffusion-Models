"""
Distributed Training Script for Conditional DDPM.

Implements the training loop with MSE-based noise prediction loss:
L = E_{t, x_0, epsilon}[||epsilon - epsilon_theta(sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*epsilon, t)||^2]

Supports multi-GPU distributed training via PyTorch DistributedDataParallel (DDP).
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.optim as optim

import os
import sys
import argparse
import yaml
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import ConditionalUNet
from src.diffusion import DiffusionProcess
from src.dataset import create_dataloader


# Setup logging
def setup_logging(rank: int, output_dir: str):
    """Setup logging for each process."""
    log_format = f"[Rank {rank}] %(asctime)s - %(levelname)s - %(message)s"
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(output_dir, f"train_rank{rank}.log"))
        ]
    )
    return logging.getLogger(__name__)


def setup_distributed() -> Tuple[int, int, int, bool]:
    """
    Setup distributed training environment.
    
    Returns:
        rank: Process rank
        local_rank: Local GPU rank
        world_size: Total number of processes
        is_distributed: Whether running in distributed mode
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        is_distributed = True
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        is_distributed = False
        
    if is_distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        
    return rank, local_rank, world_size, is_distributed


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    loss: float,
    output_dir: str,
    is_best: bool = False,
    is_distributed: bool = False
):
    """Save model checkpoint."""
    # Only save from rank 0 process in distributed training
    if is_distributed and dist.get_rank() != 0:
        return
        
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.module.state_dict() if is_distributed else model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    # Save regular checkpoint
    checkpoint_path = os.path.join(output_dir, f'checkpoint_epoch_{epoch}.pt')
    torch.save(checkpoint, checkpoint_path)
    
    # Save best model
    if is_best:
        best_path = os.path.join(output_dir, 'best_model.pt')
        torch.save(checkpoint, best_path)
        
    # Save latest checkpoint
    latest_path = os.path.join(output_dir, 'latest_checkpoint.pt')
    torch.save(checkpoint, latest_path)


def train_epoch(
    model: nn.Module,
    diffusion: DiffusionProcess,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    epoch: int,
    rank: int,
    world_size: int,
    logger: logging.Logger,
    writer: Optional[SummaryWriter] = None,
    grad_clip: float = 1.0
) -> float:
    """
    Train for one epoch.
    
    Args:
        model: The UNet model
        diffusion: Diffusion process
        dataloader: Training data loader
        optimizer: Optimizer
        epoch: Current epoch number
        rank: Process rank
        world_size: Number of processes
        logger: Logger instance
        writer: TensorBoard writer (only for rank 0)
        grad_clip: Gradient clipping value
        
    Returns:
        avg_loss: Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    # Set epoch for distributed sampler
    if hasattr(dataloader.sampler, 'set_epoch'):
        dataloader.sampler.set_epoch(epoch)
    
    # Progress bar (only for rank 0)
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Rank {rank}]") if rank == 0 else dataloader
    
    for batch_idx, batch in enumerate(pbar):
        # Get data
        x_0 = batch['x_0'].to(diffusion.device)
        condition = batch['condition'].to(diffusion.device) if batch['condition'] is not None else None
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Compute loss using diffusion process
        loss = diffusion.training_loss(model, x_0, condition)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
        # Optimizer step
        optimizer.step()
        
        # Accumulate loss
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        if rank == 0 and isinstance(pbar, tqdm):
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
        # Log to tensorboard
        if rank == 0 and writer is not None and batch_idx % 100 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/learning_rate', optimizer.param_groups[0]['lr'], global_step)
            
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    return avg_loss


def validate(
    model: nn.Module,
    diffusion: DiffusionProcess,
    dataloader: DataLoader,
    epoch: int,
    rank: int,
    logger: logging.Logger,
    writer: Optional[SummaryWriter] = None
) -> float:
    """
    Validate the model.
    
    Args:
        model: The UNet model
        diffusion: Diffusion process
        dataloader: Validation data loader
        epoch: Current epoch number
        rank: Process rank
        logger: Logger instance
        writer: TensorBoard writer (only for rank 0)
        
    Returns:
        avg_loss: Average validation loss
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            x_0 = batch['x_0'].to(diffusion.device)
            condition = batch['condition'].to(diffusion.device) if batch['condition'] is not None else None
            
            loss = diffusion.training_loss(model, x_0, condition)
            
            total_loss += loss.item()
            num_batches += 1
            
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # Log to tensorboard
    if rank == 0 and writer is not None:
        writer.add_scalar('val/loss', avg_loss, epoch)
        
    return avg_loss


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Conditional DDPM for Astronomical Image Denoising')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    
    # Model arguments
    parser.add_argument('--in_channels', type=int, default=1, help='Input channels')
    parser.add_argument('--out_channels', type=int, default=1, help='Output channels')
    parser.add_argument('--base_channels', type=int, default=64, help='Base number of channels')
    parser.add_argument('--channel_multiples', type=int, nargs='+', default=[1, 2, 4, 8], help='Channel multiples')
    parser.add_argument('--num_res_blocks', type=int, default=2, help='Number of residual blocks')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout probability')
    
    # Diffusion arguments
    parser.add_argument('--num_timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--schedule', type=str, default='cosine', choices=['linear', 'cosine'], help='Variance schedule')
    parser.add_argument('--beta_start', type=float, default=1e-4, help='Beta start for linear schedule')
    parser.add_argument('--beta_end', type=float, default=0.02, help='Beta end for linear schedule')
    
    # Conditioning arguments
    parser.add_argument('--condition_dim', type=int, default=1, help='Number of conditioning features')
    parser.add_argument('--condition_emb_dim', type=int, default=64, help='Condition embedding dimension')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size per GPU')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping')
    parser.add_argument('--save_every', type=int, default=10, help='Save checkpoint every N epochs')
    parser.add_argument('--log_every', type=int, default=100, help='Log every N batches')
    parser.add_argument('--val_every', type=int, default=5, help='Validate every N epochs')
    
    # Distributed arguments
    parser.add_argument('--distributed', action='store_true', help='Use distributed training')
    parser.add_argument('--local_rank', type=int, default=0, help='Local rank for distributed training')
    
    # Other arguments
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--config', type=str, default=None, help='Config file path')
    
    args = parser.parse_args()
    
    # Load config if provided
    if args.config:
        config = load_config(args.config)
        # Override args with config values
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)
    
    # Setup distributed training
    rank, local_rank, world_size, is_distributed = setup_distributed()
    args.local_rank = local_rank
    args.distributed = is_distributed
    
    # Set device
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    # Setup logging
    logger = setup_logging(rank, args.output_dir)
    logger.info(f"Rank {rank}/{world_size}, Device: {device}")
    logger.info(f"Arguments: {args}")
    
    # Set random seed
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    
    # Create model
    logger.info("Creating model...")
    model = ConditionalUNet(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        channel_multiples=args.channel_multiples,
        num_res_blocks=args.num_res_blocks,
        dropout=args.dropout,
        time_emb_dim=256,
        condition_dim=args.condition_dim,
        condition_emb_dim=args.condition_emb_dim
    ).to(device)
    
    # Create diffusion process
    diffusion = DiffusionProcess(
        num_timesteps=args.num_timesteps,
        schedule=args.schedule,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        device=device
    )
    
    # Wrap model with DDP if distributed
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        
    # Create optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_loss = float('inf')
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint.get('loss', float('inf'))
        
    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader = create_dataloader(
        data_dir=args.data_dir,
        split="train",
        batch_size=args.batch_size,
        num_workers=2,  # Limited to avoid hangs
        img_size=(64, 64),
        condition_features=["magnetic_field_strength"],
        distributed=is_distributed
    )
    
    val_loader = create_dataloader(
        data_dir=args.data_dir,
        split="test",
        batch_size=args.batch_size,
        num_workers=2,
        img_size=(64, 64),
        condition_features=["magnetic_field_strength"],
        distributed=is_distributed
    )
    
    # TensorBoard writer (only rank 0)
    writer = SummaryWriter(os.path.join(args.output_dir, 'logs')) if rank == 0 else None
    
    # Training loop
    logger.info("Starting training...")
    for epoch in range(start_epoch, args.num_epochs):
        epoch_start_time = time.time()
        
        # Train
        train_loss = train_epoch(
            model, diffusion, train_loader, optimizer,
            epoch, rank, world_size, logger, writer, args.grad_clip
        )
        
        # Validate
        val_loss = None
        if (epoch + 1) % args.val_every == 0:
            val_loss = validate(model, diffusion, val_loader, epoch, rank, logger, writer)
            
        # Step scheduler
        scheduler.step()
        
        # Log epoch summary
        epoch_time = time.time() - epoch_start_time
        if rank == 0:
            log_msg = f"Epoch {epoch}: Train Loss = {train_loss:.6f}"
            if val_loss is not None:
                log_msg += f", Val Loss = {val_loss:.6f}"
            log_msg += f", Time = {epoch_time:.2f}s"
            logger.info(log_msg)
            
            if writer is not None:
                writer.add_scalar('epoch/train_loss', train_loss, epoch)
                if val_loss is not None:
                    writer.add_scalar('epoch/val_loss', val_loss, epoch)
                    
        # Save checkpoint
        if rank == 0 and (epoch + 1) % args.save_every == 0:
            current_loss = val_loss if val_loss is not None else train_loss
            is_best = current_loss < best_loss
            if is_best:
                best_loss = current_loss
            save_checkpoint(
                model, optimizer, epoch, current_loss,
                os.path.join(args.output_dir, 'checkpoints'),
                is_best=is_best,
                is_distributed=is_distributed
            )
            
    # Cleanup
    if writer is not None:
        writer.close()
    cleanup_distributed()
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()

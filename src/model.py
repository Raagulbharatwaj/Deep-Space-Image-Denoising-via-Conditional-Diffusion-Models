"""
Conditional UNet for Denoising Diffusion Probabilistic Model.
Simplified architecture with correct skip connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        device = timesteps.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ConditionEmbedding(nn.Module):
    """MLP for conditioning metadata."""
    
    def __init__(self, condition_dim: int, embedding_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(condition_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        if condition.dim() == 1:
            condition = condition.unsqueeze(-1)
        return self.mlp(condition)


class ResBlock(nn.Module):
    """Residual block with time and condition conditioning."""
    
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, cond_emb_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        
        self.time_proj = nn.Linear(time_emb_dim, out_ch)
        self.cond_proj = nn.Linear(cond_emb_dim, out_ch)
        
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout)
        
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, c_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.gn1(h)
        h = F.silu(h)
        
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = h + self.cond_proj(c_emb)[:, :, None, None]
        
        h = self.conv2(h)
        h = self.gn2(h)
        h = F.silu(h)
        h = self.dropout(h)
        
        return h + self.residual(x)


class AttentionBlock(nn.Module):
    """Self-attention block."""
    
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        assert channels % num_heads == 0
        
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        
        head_dim = C // self.num_heads
        q = q.view(B, self.num_heads, head_dim, H * W).transpose(-2, -1)
        k = k.view(B, self.num_heads, head_dim, H * W).transpose(-2, -1)
        v = v.view(B, self.num_heads, head_dim, H * W).transpose(-2, -1)
        
        scale = head_dim ** -0.5
        attn = torch.softmax(q @ k.transpose(-2, -1) * scale, dim=-1)
        out = attn @ v
        
        out = out.transpose(-2, -1).reshape(B, C, H, W)
        out = self.proj(out)
        
        return x + out


class ConditionalUNet(nn.Module):
    """
    Conditional UNet for noise prediction in diffusion models.
    Simplified architecture with correct skip connections.
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_multiples: List[int] = [1, 2, 4, 8],
        num_res_blocks: int = 2,
        dropout: float = 0.1,
        time_emb_dim: int = 256,
        condition_dim: int = 1,
        condition_emb_dim: int = 64
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.channel_multiples = channel_multiples
        
        # Embeddings
        self.time_embed = TimeEmbedding(time_emb_dim)
        self.condition_embed = ConditionEmbedding(condition_dim, condition_emb_dim)
        
        # Input projection
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        
        # Build encoder - track channels at each level
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        
        ch = base_channels
        for i, mult in enumerate(channel_multiples):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(ch, out_ch, time_emb_dim, condition_emb_dim, dropout))
                ch = out_ch
            self.down_blocks.append(blocks)
            
            if i < len(channel_multiples) - 1:
                self.down_samples.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
            else:
                self.down_samples.append(None)
                
        # Bottleneck
        self.mid_block1 = ResBlock(ch, ch, time_emb_dim, condition_emb_dim, dropout)
        self.mid_attn = AttentionBlock(ch)
        self.mid_block2 = ResBlock(ch, ch, time_emb_dim, condition_emb_dim, dropout)
        
        # Build decoder
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        
        for i, mult in enumerate(reversed(channel_multiples)):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            
            # num_res_blocks + 1 for skip connections
            for _ in range(num_res_blocks + 1):
                blocks.append(ResBlock(ch + out_ch, out_ch, time_emb_dim, condition_emb_dim, dropout))
                ch = out_ch
            self.up_blocks.append(blocks)
            
            if i < len(channel_multiples) - 1:
                self.up_samples.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(ch, ch, 3, padding=1)
                ))
            else:
                self.up_samples.append(None)
                
        # Output projection
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, out_channels, 3, padding=1)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the Conditional UNet.
        
        Args:
            x: Noisy input image [B, C_in, H, W]
            timesteps: Diffusion timestep indices [B]
            condition: Optional conditioning metadata [B, condition_dim]
            
        Returns:
            noise_pred: Predicted noise [B, C_out, H, W]
        """
        # Embed timesteps
        t_emb = self.time_embed(timesteps)
        
        # Embed conditions
        if condition is None:
            condition = torch.zeros(x.shape[0], 1, device=x.device)
        c_emb = self.condition_embed(condition)
        
        # Input projection
        h = self.input_conv(x)
        
        # Store skip connections
        skips = []
        
        # Encoder
        for blocks, downsample in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                h = block(h, t_emb, c_emb)
                skips.append(h)
            if downsample is not None:
                h = downsample(h)
                
        # Bottleneck
        h = self.mid_block1(h, t_emb, c_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb, c_emb)
        
        # Decoder
        for blocks, upsample in zip(self.up_blocks, self.up_samples):
            for block in blocks:
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = block(h, t_emb, c_emb)
            if upsample is not None:
                h = upsample(h)
                
        # Output projection
        return self.output_conv(h)


if __name__ == "__main__":
    # Quick test
    model = ConditionalUNet(
        in_channels=1, out_channels=1,
        base_channels=32, channel_multiples=[1, 2, 4],
        num_res_blocks=1, dropout=0.0,
        condition_dim=1, condition_emb_dim=32
    )
    
    x = torch.randn(2, 1, 64, 64)
    t = torch.randint(0, 1000, (2,))
    c = torch.randn(2, 1)
    
    print("Testing model forward pass...")
    out = model(x, t, c)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print("Test passed!")

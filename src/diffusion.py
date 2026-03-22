"""
Forward and Reverse Diffusion Process for Conditional DDPM.

Implements the forward noise-addition process with variance schedule
and the reverse denoising process for 2D mass surface density maps.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


class DiffusionProcess:
    """
    Implements the forward diffusion process q(x_t|x_0) and reverse process p(x_{t-1}|x_t).
    
    The forward process gradually adds Gaussian noise according to a variance schedule:
    q(x_t | x_{t-1}) = N(x_t; sqrt(1-beta_t) * x_{t-1}, beta_t * I)
    
    Through reparameterization, we can sample x_t directly from x_0:
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
    where epsilon ~ N(0, I)
    
    Args:
        num_timesteps: Number of diffusion timesteps T (default: 1000)
        schedule: Variance schedule type - "linear" or "cosine" (default: "cosine")
        beta_start: Starting value for beta in linear schedule (default: 1e-4)
        beta_end: Ending value for beta in linear schedule (default: 0.02)
        device: Computation device (default: "cuda" if available, else "cpu")
    """
    
    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: Optional[str] = None
    ):
        self.num_timesteps = num_timesteps
        self.schedule = schedule
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Pre-compute variance schedule parameters
        self._compute_variance_schedule()
        
    def _compute_variance_schedule(self):
        """
        Compute the variance schedule parameters (beta, alpha, alpha_bar).
        
        Linear schedule: beta_t = beta_start + t * (beta_end - beta_start) / (T-1)
        Cosine schedule: alpha_bar_t = f(t) / f(0) where f(t) = cos((t/T + s) / (1+s) * pi/2)^2
        """
        if self.schedule == "linear":
            # Linear schedule from beta_start to beta_end
            self.betas = torch.linspace(
                self.beta_start, self.beta_end, self.num_timesteps, device=self.device
            )
        elif self.schedule == "cosine":
            # Cosine schedule (improved diffusion training)
            s = 0.008  # Offset to prevent beta from being too small at t=0
            steps = self.num_timesteps + 1
            x = torch.linspace(0, self.num_timesteps, steps, device=self.device)
            
            # Compute alphas_cumprod using cosine schedule
            alphas_cumprod = torch.cos(((x / self.num_timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]  # Normalize
            
            # Compute betas from alphas_cumprod
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}. Choose 'linear' or 'cosine'.")
        
        # Compute alpha values
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([
            torch.tensor([1.0], device=self.device),
            self.alphas_cumprod[:-1]
        ])
        
        # Pre-compute values for efficient sampling
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)
        
        # Posterior variance for reverse process
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            torch.sqrt(self.alphas) * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward diffusion process: sample x_t from x_0 using reparameterization trick.
        
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        
        Args:
            x_0: Clean input data [B, C, H, W]
            t: Timestep indices [B]
            noise: Optional pre-generated noise (for reproducibility)
            
        Returns:
            x_t: Noisy data at timestep t [B, C, H, W]
        """
        if noise is None:
            noise = torch.randn_like(x_0)
            
        # Gather pre-computed values for the given timesteps
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        # Reparameterization trick
        x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
        
        return x_t
        
    def predict_start_from_noise(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """
        Predict x_0 from x_t and predicted noise.
        
        x_0 = (x_t - sqrt(1 - alpha_bar_t) * noise) / sqrt(alpha_bar_t)
        
        Args:
            x_t: Noisy image at timestep t
            t: Timestep indices
            noise: Predicted noise
            
        Returns:
            Predicted x_0
        """
        sqrt_recip_alphas_cumprod_t = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_recipm1_alphas_cumprod_t = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * noise
        
    def q_posterior_mean_variance(self, x_0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute posterior mean and variance for q(x_{t-1} | x_t, x_0).
        
        Args:
            x_0: Predicted clean image
            x_t: Noisy image at timestep t
            t: Timestep indices
            
        Returns:
            posterior_mean: Mean of posterior distribution
            posterior_variance: Variance of posterior
            posterior_log_variance: Log variance (clipped)
        """
        posterior_mean = (
            self.posterior_mean_coef1[t].view(-1, 1, 1, 1) * x_0 +
            self.posterior_mean_coef2[t].view(-1, 1, 1, 1) * x_t
        )
        posterior_variance = self.posterior_variance[t].view(-1, 1, 1, 1)
        posterior_log_variance = self.posterior_log_variance_clipped[t].view(-1, 1, 1, 1)
        
        return posterior_mean, posterior_variance, posterior_log_variance
        
    def p_mean_variance(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor, condition: Optional[torch.Tensor] = None, clip_denoised: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute mean and variance for reverse process p(x_{t-1} | x_t).
        
        Args:
            model: The denoising UNet model
            x_t: Noisy image at timestep t
            t: Timestep indices
            condition: Optional conditioning metadata
            clip_denoised: Whether to clamp predicted x_0 to [-1, 1]
            
        Returns:
            model_mean: Predicted mean
            model_variance: Predicted variance
            model_log_variance: Log variance
        """
        # Predict noise
        pred_noise = model(x_t, t, condition)
        
        # Predict x_0 from noise
        x_recon = self.predict_start_from_noise(x_t, t, pred_noise)
        
        if clip_denoised:
            x_recon = torch.clamp(x_recon, -1.0, 1.0)
            
        # Compute posterior
        model_mean, model_variance, model_log_variance = self.q_posterior_mean_variance(x_recon, x_t, t)
        
        return model_mean, model_variance, model_log_variance
        
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor, condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Sample x_{t-1} from the model at timestep t.
        
        Args:
            model: The denoising UNet model
            x_t: Noisy image at timestep t
            t: Current timestep index
            condition: Optional conditioning metadata
            
        Returns:
            x_{t-1}: Denoised image at previous timestep
        """
        # Get mean and variance
        mean, _, log_variance = self.p_mean_variance(model, x_t, t, condition)
        
        # No noise at t=0
        noise = torch.randn_like(x_t) if t[0] > 0 else torch.zeros_like(x_t)
        
        # Sample x_{t-1}
        x_prev = mean + torch.exp(0.5 * log_variance) * noise
        
        return x_prev
        
    def p_sample_loop(self, model: nn.Module, shape: Tuple[int, ...], condition: Optional[torch.Tensor] = None, num_inference_steps: Optional[int] = None) -> torch.Tensor:
        """
        Generate samples from the model using the full reverse diffusion process.
        
        Args:
            model: The denoising UNet model
            shape: Shape of the output tensor (B, C, H, W)
            condition: Optional conditioning metadata [B, condition_dim]
            num_inference_steps: Number of denoising steps (default: num_timesteps)
            
        Returns:
            x_0: Generated clean samples
        """
        batch_size = shape[0]
        device = next(model.parameters()).device
        
        # Start from pure noise
        x = torch.randn(shape, device=device)
        
        # Use all timesteps or specified number
        num_steps = num_inference_steps or self.num_timesteps
        timesteps = torch.linspace(self.num_timesteps - 1, 0, num_steps, dtype=torch.long, device=device)
        
        # Iteratively denoise
        for i, t in enumerate(timesteps):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t_batch, condition)
            
        return x
        
    def training_loss(self, model: nn.Module, x_0: torch.Tensor, condition: Optional[torch.Tensor] = None, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute the training loss for noise prediction.
        
        Loss: L = E_{t, x_0, epsilon}[||epsilon - epsilon_theta(sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*epsilon, t)||^2]
        
        Args:
            model: The denoising UNet model
            x_0: Clean input data [B, C, H, W]
            condition: Optional conditioning metadata [B, condition_dim]
            noise: Optional pre-generated noise (for reproducibility)
            
        Returns:
            loss: MSE loss between predicted and actual noise
        """
        batch_size = x_0.shape[0]
        device = x_0.device
        
        # Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)
        
        # Sample noise
        if noise is None:
            noise = torch.randn_like(x_0)
            
        # Generate noisy sample x_t using forward diffusion
        x_t = self.q_sample(x_0, t, noise)
        
        # Predict noise using the model
        pred_noise = model(x_t, t, condition)
        
        # Compute MSE loss
        loss = nn.functional.mse_loss(pred_noise, noise)
        
        return loss


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """
    Create sinusoidal timestep embeddings.
    
    Uses the transformer-style positional encoding:
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    Args:
        timesteps: Timestep indices [B] or [B, 1]
        embedding_dim: Dimension of the embedding
        
    Returns:
        embeddings: Sinusoidal embeddings [B, embedding_dim]
    """
    half_dim = embedding_dim // 2
    
    # Create frequency embeddings
    emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    
    # Ensure timesteps is 1D
    timesteps = timesteps.view(-1)
    
    # Compute embeddings
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    
    # Pad if embedding_dim is odd
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
        
    return emb

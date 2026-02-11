import torch
import numpy as np


class MaskGenerator:
    """
    Generate random masks for masked reconstruction pretext task.
    Masks 15-20% of positions in the input window.
    """
    def __init__(self, mask_ratio=0.15, use_mask_token=False, mask_token_value=0.0):
        """
        Args:
            mask_ratio: Percentage of positions to mask (default: 0.15 = 15%)
            use_mask_token: If True, use learnable mask token (future enhancement)
            mask_token_value: Value to use for masked positions (default: 0.0)
        """
        self.mask_ratio = mask_ratio
        self.use_mask_token = use_mask_token
        self.mask_token_value = mask_token_value
    
    def generate_mask(self, x):
        """
        Generate random mask for input tensor.
        
        Args:
            x: Input tensor of shape (batch_size, channels, window_size)
        
        Returns:
            mask: Boolean tensor of shape (batch_size, channels, window_size)
                  True indicates masked position
        """
        batch_size, channels, window_size = x.shape
        total_positions = channels * window_size
        
        # Calculate number of positions to mask
        num_masked = int(total_positions * self.mask_ratio)
        
        # Ensure at least 1 position is masked
        num_masked = max(1, num_masked)
        
        # Generate mask for each sample in batch
        mask = torch.zeros(batch_size, channels, window_size, dtype=torch.bool, device=x.device)
        
        for b in range(batch_size):
            # Randomly select positions to mask
            flat_indices = torch.randperm(total_positions, device=x.device)[:num_masked]
            
            # Convert flat indices to (channel, time) coordinates
            for idx in flat_indices:
                c = idx // window_size
                t = idx % window_size
                mask[b, c, t] = True
        
        return mask
    
    def apply_mask(self, x, mask=None):
        """
        Apply mask to input tensor.
        
        Args:
            x: Input tensor of shape (batch_size, channels, window_size)
            mask: Optional mask tensor. If None, generates a new mask.
        
        Returns:
            masked_x: Masked input tensor
            mask: The mask used
        """
        if mask is None:
            mask = self.generate_mask(x)
        
        masked_x = x.clone()
        masked_x[mask] = self.mask_token_value
        
        return masked_x, mask

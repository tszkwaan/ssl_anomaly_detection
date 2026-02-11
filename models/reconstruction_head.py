import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconstructionHead(nn.Module):
    """
    Decoder to reconstruct original input from CNN features.
    Maps from (batch_size, 128, 15) to (batch_size, 75, 100).
    """
    def __init__(self, configs):
        super(ReconstructionHead, self).__init__()
        
        # Input: CNN features (batch_size, final_out_channels, features_len)
        # Output: Reconstructed input (batch_size, input_channels, window_size)
        
        input_channels = configs.input_channels
        final_out_channels = configs.final_out_channels
        features_len = configs.features_len
        window_size = configs.window_size if hasattr(configs, 'window_size') else 100
        
        # Upsample temporal dimension: features_len -> window_size
        # Using transposed convolutions to upsample
        
        # Calculate approximate upsampling needed
        # features_len (e.g., 15) -> window_size (e.g., 100)
        # Need to upsample by factor of ~window_size/features_len
        
        # Lightweight decoder: Use interpolation + simple conv instead of heavy ConvTranspose
        # This is much faster while still effective
        self.temporal_upsample = nn.Sequential(
            # First: Interpolate temporal dimension (fast)
            # Then: Simple conv to reduce channels and match input
            nn.Conv1d(final_out_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, input_channels, kernel_size=1)
        )
        
        self.window_size = window_size
    
    def forward(self, features):
        """
        Reconstruct original input from CNN features.
        
        Args:
            features: CNN features of shape (batch_size, final_out_channels, features_len)
        
        Returns:
            reconstructed: Reconstructed input of shape (batch_size, input_channels, window_size)
        """
        # features: (batch_size, final_out_channels, features_len)
        # First interpolate temporal dimension (fast operation)
        if features.shape[2] != self.window_size:
            features = F.interpolate(
                features, 
                size=self.window_size, 
                mode='linear', 
                align_corners=False
            )
        
        # Then apply lightweight conv layers
        reconstructed = self.temporal_upsample(features)
        
        # reconstructed: (batch_size, input_channels, window_size)
        return reconstructed

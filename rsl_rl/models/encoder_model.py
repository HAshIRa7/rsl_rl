import torch
import torch.nn as nn 

class CustomEncoderModule(nn.Module):
    def __init__(self, actor_obs_dim=98):
        super().__init__()
        self.encoder_output_dim = 128
        self.actor_obs_dim = actor_obs_dim
        self.cnn = nn.Conv2d(1, self.encoder_output_dim-3, kernel_size=3, padding=1)
        self.projection = nn.Linear(actor_obs_dim, self.encoder_output_dim)
        self.multihead_attn = nn.MultiheadAttention(self.encoder_output_dim, num_heads=8, batch_first=True)
    
    def forward(self, height_map_scan, actor_obs=None):
        projected_actor_obs = self.projection(actor_obs).unsqueeze(dim=1)
        map_features = torch.concat(
            (
                height_map_scan,
                self.cnn(height_map_scan[:, :, :, 2:].permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            ),
            dim=-1
        ).flatten(start_dim=1, end_dim=2)
        attn_output, _ = self.multihead_attn(projected_actor_obs, map_features, map_features)
        
        return attn_output[:, 0, :]
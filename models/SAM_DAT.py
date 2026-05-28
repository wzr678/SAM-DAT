
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange, Reduce


class PatchEmbed(nn.Module):
    """Segment the 2D image into patches and embed them"""

    def __init__(self, img_size=10, patch_size=2, in_chans=30, embed_dim=64, norm_layer=nn.LayerNorm):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b c h w -> b (h w) c')
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)  # [B, num_patches, embed_dim]
        x = self.norm(x)
        H = W = self.img_size // self.patch_size
        return x, (H, W)


class MultiBranchLocalFeature(nn.Module):
    """Local feature extraction module (dual-branch fusion)"""

    def __init__(self, in_chans=30, embed_dim=64):
        super().__init__()
        # Branch 1: Double convolutional residual path
        self.conv_branch = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        # Branch 2: Multi-scale 3D Convolutional paths
        self.conv3d_1 = nn.Sequential(
            Rearrange('b c h w -> b 1 c h w'),
            nn.Conv3d(1, 10, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            Rearrange('b d c h w -> b (d c) h w')
        )
        self.conv3d_2 = nn.Sequential(
            Rearrange('b c h w -> b 1 c h w'),
            nn.Conv3d(1, 10, kernel_size=(5, 1, 1), padding=(2, 0, 0)),
            Rearrange('b d c h w -> b (d c) h w')
        )
        self.conv3d_3 = nn.Sequential(
            Rearrange('b c h w -> b 1 c h w'),
            nn.Conv3d(1, 10, kernel_size=(7, 1, 1), padding=(3, 0, 0)),
            Rearrange('b d c h w -> b (d c) h w')
        )

        # fusion levels
        # self.fuse = nn.Conv2d(4 * embed_dim, embed_dim, kernel_size=1)
        self.fuse = nn.Conv2d(3 * 100 + embed_dim, embed_dim, kernel_size=1)

    def forward(self, x):
        # Input: [B, 30, 10, 10]
        # Branch 1 processing
        conv_out = self.conv_branch(x)  # [B, 64, 10, 10]

        # Branch 2 processing
        chunks = torch.chunk(x, 3, dim=1)  # 3x[B,10,10,10]
        c1 = self.conv3d_1(chunks[0])  # [B,100,10,10]
        c2 = self.conv3d_2(chunks[1])  # [B,100,10,10]
        c3 = self.conv3d_3(chunks[2])  # [B,100,10,10]

        # Spliced and fused
        concat = torch.cat([c1, c2, c3, conv_out], dim=1)  # [B,364,10,10]
        return self.fuse(concat)  # [B,64,10,10]


class TransformerBlock(nn.Module):
    """Improved Transformer module (supporting V feature fusion)"""

    def __init__(self, embed_dim=64, num_heads=8, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        # V feature fusion layer
        self.v_fusion = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # FFN
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, local_feat=None):
        # Input: [B, num_patches, embed_dim]
        # local_feat: [B, num_patches, embed_dim] (From local features)
        residual = x

        # Self-attention mechanism (with V-feature fusion)
        q = k = self.norm1(x)
        v = x if local_feat is None else torch.cat([x, local_feat], dim=-1)
        v = self.v_fusion(v) if local_feat is not None else v

        attn_out, _ = self.attn(q, k, v)
        x = residual + attn_out

        # FFN
        x = x + self.ffn(self.norm2(x))
        return x


class FeatureFusionModule(nn.Module):
    """Feature fusion module (Cross-layer feature interaction)"""

    def __init__(self):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, feat1, feat2):
        # Feature map adjustment (ensuring consistent spatial dimensions)
        if feat1.shape[-2:] != feat2.shape[-2:]:
            feat1 = nn.functional.interpolate(feat1, size=feat2.shape[-2:], mode='bilinear')

        # Pixel by pixel multiplication
        mul_feat = feat1 * feat2

        # Feature map stitching
        concat = torch.stack([feat1, feat2], dim=1)  # [B,2,C,H,W]

        # Spatial attention fusion
        spatial_attn = self.fuse(concat.mean(dim=2, keepdim=True).squeeze())  # [B,1,H,W]

        # weight fusion
        fused = mul_feat + spatial_attn * feat1 + (1 - spatial_attn) * feat2
        return fused


class GlobalFeatureReconstructor(nn.Module):
    """Global feature reconstruction module"""

    def __init__(self, embed_dim=64, num_layers=3, num_heads=8, img_size=10, patch_size=2):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, embed_dim, embed_dim)
        self.patch_embed2 = PatchEmbed(img_size, patch_size, 30, embed_dim)
        self.num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim))

        # Transformer block
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)
        ])

        # Feature fusion module
        self.fuse_modules = nn.ModuleList([FeatureFusionModule() for _ in range(num_layers - 1)])

        # Feature reconfigurator
        self.reconstructor = nn.Sequential(
            nn.Conv2d(embed_dim, 30, 1),  # Reconstruct to the original number of channels
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

    def forward(self, x, local_feat):
        # Input: [B, C, H, W] (From the Local Feature module)
        # Convert to sequence
        x_seq, (H, W) = self.patch_embed(x)  # [B, num_patches, embed_dim]
        x_seq = x_seq + self.pos_embed

        # Prepare local features (identical embeddings)
        local_seq, _ = self.patch_embed2(local_feat)

        # Store the output of each layer
        features = []
        for i, blk in enumerate(self.blocks):
            x_seq = blk(x_seq, local_seq)
            features.append(x_seq)

        # Feature map conversion
        spatial_feats = []
        for feat in features:
            # [B, num_patches, C] -> [B, C, H, W]
            spatial_feats.append(Rearrange('b (h w) c -> b c h w', h=H, w=W)(feat))

        # Cross-layer feature fusion
        fused = spatial_feats[0]
        for i in range(len(spatial_feats) - 1):
            fused = self.fuse_modules[i](fused, spatial_feats[i + 1])   # [B, 64, 5, 5]

        # Reconstruct to the original input size
        reconstructed = self.reconstructor(fused)
        return reconstructed, fused


class HSI_Classifier(nn.Module):
    """HSI Classification Model (Complete Architecture)"""

    def __init__(self, embed_dim=64, img_size=10, num_classes=9):
        super().__init__()
        # Local feature extraction
        self.local_feature = MultiBranchLocalFeature(30, embed_dim)

        # Global feature reconstruction
        self.global_reconstructor = GlobalFeatureReconstructor(
            embed_dim, num_layers=3, img_size=img_size
        )

        # Classification Head
        self.classifier = nn.Sequential(
            Reduce('b c h w -> b c', 'mean'),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )

        # Auxiliary classifier (using reconstructed features)
        self.aux_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(30, num_classes)
        )

    def forward(self, x):
        # Input: [B, 1, 30, 10, 10]
        x = x.squeeze(1)  # [B, 30, 10, 10]

        # Local feature extraction
        local_feat = self.local_feature(x)  # [B, 64, 10, 10]

        # Global feature reconstruction
        reconstructed, global_feat = self.global_reconstructor(local_feat, x)

        # Classification (using global features)
        cls_logits = self.classifier(global_feat)

        return cls_logits, reconstructed
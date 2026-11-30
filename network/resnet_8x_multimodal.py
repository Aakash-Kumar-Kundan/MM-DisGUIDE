"""
Multimodal ResNet8x student for DisGUIDE.

New file — does NOT modify resnet_8x.py, ensemble.py, or any file the
image-only baseline depends on.

Architecture:
  - Backbone: reuses ResNet18_8x's convolutional layers (conv1→layer4) unchanged.
    The backbone's final avg_pool + linear classification head is bypassed;
    instead we extract the spatial feature map [B, 512, 4, 4] before pooling.
  - Text branch: frozen GloVe embeddings [100, 300] → learnable linear adapter
    → text tokens [100, feat_dim].
  - Fusion: image tokens [B, 16, 512] attend over text tokens [B, 100, 512]
    via nn.MultiheadAttention, then mean-pool to [B, 512] → linear head.
  - Output: [B, num_classes] — identical shape/type to the original ResNet18_8x.

EnsembleMultimodal mirrors Ensemble's exact interface so train.py works
unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ensemble import Ensemble
from .resnet_8x import ResNet18_8x


# ---------------------------------------------------------------------------
# Text encoder
# ---------------------------------------------------------------------------

class GroundedTextEncoder(nn.Module):
    """
    Wraps frozen GloVe embeddings with a small learnable adapter projection.

    text_control (fixed at construction):
      None / 'none' : use real GloVe embeddings  [paper's main condition]
      'shuffle'     : randomly permute class rows each forward pass  [ablation]
      'random'      : replace with fresh Gaussian noise each forward pass  [ablation]
    """
    def __init__(self, glove_matrix: torch.Tensor, embed_dim: int,
                 text_control=None):
        super().__init__()
        # Register as buffer: moved with .to(device), saved in state_dict,
        # but NOT a learnable parameter — frozen GloVe content.
        self.register_buffer("glove_embeddings", glove_matrix)
        self.adapter = nn.Linear(glove_matrix.shape[1], embed_dim)
        # Normalise text_control: treat string 'none' same as None
        self.text_control = None if (text_control is None or text_control == 'none') \
                            else text_control

    def forward(self) -> torch.Tensor:
        """Returns text token matrix [num_classes, embed_dim]."""
        emb = self.glove_embeddings                    # [K, 300], frozen
        if self.text_control == "shuffle":
            emb = emb[torch.randperm(emb.shape[0], device=emb.device)]
        elif self.text_control == "random":
            emb = torch.randn_like(emb)
        return self.adapter(emb)                       # [K, embed_dim]


# ---------------------------------------------------------------------------
# Single multimodal student model
# ---------------------------------------------------------------------------

class MultimodalResNet8x(nn.Module):
    """
    Drop-in replacement for a single ResNet18_8x student.
    Output shape: [B, num_classes] — identical to the original.

    Feature extraction
    ------------------
    We instantiate a full ResNet18_8x, strip its pooling+linear, and call
    the remaining sub-modules (conv1, bn1, layer1-4) directly.
    For 32×32 CIFAR input the spatial map after layer4 is [B, 512, 4, 4]
    → 16 image tokens of dimension 512, suitable for cross-attention.
    """
    def __init__(self, num_classes: int, glove_matrix: torch.Tensor,
                 text_control=None, feat_dim: int = 512, num_heads: int = 8):
        super().__init__()

        # ----- backbone (convolutional layers only) -----
        base = ResNet18_8x(num_classes=num_classes)
        # Expose the conv blocks as direct children so .to(device) moves them.
        self.bb_conv1  = base.conv1
        self.bb_bn1    = base.bn1
        self.bb_layer1 = base.layer1
        self.bb_layer2 = base.layer2
        self.bb_layer3 = base.layer3
        self.bb_layer4 = base.layer4
        # base.linear and base.normalize are intentionally NOT stored here;
        # classification is handled by self.head below.

        # ----- text branch -----
        self.text_encoder = GroundedTextEncoder(glove_matrix, feat_dim,
                                                text_control)

        # ----- cross-attention fusion -----
        self.cross_attn  = nn.MultiheadAttention(embed_dim=feat_dim,
                                                  num_heads=num_heads,
                                                  batch_first=True)
        self.text_proj   = nn.Linear(feat_dim, feat_dim)
        self.img_norm    = nn.LayerNorm(feat_dim)
        self.text_norm   = nn.LayerNorm(feat_dim)
        self.post_norm   = nn.LayerNorm(feat_dim)

        # ----- classification head -----
        self.head = nn.Linear(feat_dim, num_classes)

        self._init_new_weights()

    def _init_new_weights(self):
        """Xavier-init the new (non-backbone) linear layers."""
        for m in [self.cross_attn, self.text_proj, self.head]:
            if isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight)
                nn.init.xavier_uniform_(m.out_proj.weight)
                if m.in_proj_bias is not None:
                    nn.init.zeros_(m.in_proj_bias)
                if m.out_proj.bias is not None:
                    nn.init.zeros_(m.out_proj.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run backbone conv layers (NO avg_pool, NO linear).
        Input:  [B, 3, 32, 32]
        Output: [B, 512, 4, 4]  (spatial map after layer4)
        """
        out = F.relu(self.bb_bn1(self.bb_conv1(x)))   # [B, 64, 32, 32]
        out = self.bb_layer1(out)                       # [B, 64, 32, 32]
        out = self.bb_layer2(out)                       # [B, 128, 16, 16]
        out = self.bb_layer3(out)                       # [B, 256,  8,  8]
        out = self.bb_layer4(out)                       # [B, 512,  4,  4]
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns [B, num_classes] logits — same shape/type as ResNet18_8x.forward().
        """
        B = x.shape[0]

        # --- image tokens ---
        spatial    = self.backbone_features(x)              # [B, 512, 4, 4]
        img_tokens = spatial.flatten(2).transpose(1, 2)     # [B, 16, 512]

        # --- text tokens (same for all items in the batch) ---
        text_emb   = self.text_encoder()                            # [K, 512]
        text_emb   = text_emb.unsqueeze(0).expand(B, -1, -1)       # [B, K, 512]

        # --- normalise before attention ---
        img_n  = self.img_norm(img_tokens)
        text_n = self.text_norm(self.text_proj(text_emb))

        # --- cross-attention: images attend to text ---
        attn_out, _ = self.cross_attn(query=img_n, key=text_n, value=text_n)
        fused = self.post_norm(img_n + attn_out)                    # [B, 16, 512]

        # --- pool and classify ---
        return self.head(fused.mean(dim=1))                         # [B, num_classes]


# ---------------------------------------------------------------------------
# Ensemble wrapper — mirrors Ensemble's exact public interface
# ---------------------------------------------------------------------------

class EnsembleMultimodal(Ensemble):
    """
    Wraps ensemble_size MultimodalResNet8x clones.
    Public interface is identical to Ensemble so train.py works unchanged:
      .forward(x, idx=-1), .size(), .get_model_by_idx(i), .variance(x)
    """
    def __init__(self, ensemble_size: int, num_classes: int,
                 glove_matrix: torch.Tensor, text_control=None):
        nn.Module.__init__(self)
        self.subnets = nn.ModuleList([
            MultimodalResNet8x(num_classes=num_classes,
                               glove_matrix=glove_matrix,
                               text_control=text_control)
            for _ in range(ensemble_size)
        ])

    def forward(self, x: torch.Tensor, idx: int = -1) -> torch.Tensor:
        if idx >= 0:
            return self.subnets[idx].forward(x)           # [B, num_classes]
        results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
        return torch.stack(results, dim=1)                 # [B, E, num_classes]

    def variance(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
            return torch.var(F.softmax(torch.stack(results, dim=1), dim=-1), dim=1)

    def size(self) -> int:
        return len(self.subnets)

    def get_model_by_idx(self, idx: int) -> MultimodalResNet8x:
        return self.subnets[idx]


# ---------------------------------------------------------------------------
# Semantic Prototype Construction Helper (DeViSE / Hyperspherical Prototypes)
# ---------------------------------------------------------------------------

def build_semantic_prototypes(raw_matrix: torch.Tensor, k: int = 10,
                              text_control: str = 'none') -> torch.Tensor:
    """
    Constructs frozen k-dimensional semantic prototypes from 100 class vectors:
      1. Center: subtract the mean of all 100 vectors
      2. L2-normalize each vector
      3. Reduce to k dims via PCA fit ONLY on these 100 centered/normalized vectors
      4. L2-normalize again after reduction
      5. If text_control == 'shuffle', randomly permute class assignment BEFORE freezing
    """
    if text_control == 'random':
        raw = torch.randn(raw_matrix.shape[0], raw_matrix.shape[1], dtype=torch.float32)
    else:
        raw = raw_matrix.clone().float()

    # 1. Center
    centered = raw - raw.mean(dim=0, keepdim=True)
    # 2. L2-normalize
    normed = F.normalize(centered, p=2, dim=1)
    # 3. PCA to k dims (SVD on centered data)
    normed_centered = normed - normed.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(normed_centered, full_matrices=False)
    reduced = normed_centered @ Vh[:k, :].T
    # 4. L2-normalize again after reduction
    prototypes = F.normalize(reduced, p=2, dim=1)

    # 5. Permute class assignment if shuffle control requested
    if text_control == 'shuffle':
        perm = torch.randperm(prototypes.shape[0])
        prototypes = prototypes[perm]

    return prototypes


# ---------------------------------------------------------------------------
# Multimodal ResNet8x with Bottlenecked, Frozen Semantic Prototype Head
# ---------------------------------------------------------------------------

class MultimodalResNet8xPrototype(nn.Module):
    """
    Student model with a bottlenecked, frozen (or learned) semantic prototype classifier:
      1. ResNet18_8x conv backbone -> global-average-pool to 512-d.
      2. ONE learnable Linear(512, k) image projection -> L2-normalized.
      3. Logits = scale * (normalized_image_proj @ prototypes.T), where prototypes
         is either a frozen [100, k] buffer (none/shuffle/random) or a trainable nn.Parameter
         (learned), and scale is a learnable cosine temperature scalar.
    """
    def __init__(self, num_classes: int, prototypes: Optional[torch.Tensor] = None,
                 proto_dim: int = 10, text_control: str = 'none'):
        super().__init__()
        base = ResNet18_8x(num_classes=num_classes)
        self.bb_conv1  = base.conv1
        self.bb_bn1    = base.bn1
        self.bb_layer1 = base.layer1
        self.bb_layer2 = base.layer2
        self.bb_layer3 = base.layer3
        self.bb_layer4 = base.layer4

        self.proto_dim = proto_dim
        self.text_control = text_control

        if text_control == 'learned':
            # Prototype table is initialized randomly and NOT frozen (trainable nn.Parameter)
            if prototypes is not None:
                self.prototypes = nn.Parameter(prototypes.clone())
            else:
                self.prototypes = nn.Parameter(torch.randn(num_classes, proto_dim))
        else:
            # Stored as frozen buffer (not nn.Parameter) — no learnable adapter on text side
            assert prototypes is not None, "prototypes tensor required when text_control != 'learned'"
            self.register_buffer("prototypes", prototypes)  # [num_classes, k]

        self.proj = nn.Linear(512, proto_dim, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)
        # Learnable cosine scaling scalar initialized ~16.0 (ArcFace/CosFace style)
        self.scale = nn.Parameter(torch.tensor(16.0))

    def backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bb_bn1(self.bb_conv1(x)))
        out = self.bb_layer1(out)
        out = self.bb_layer2(out)
        out = self.bb_layer3(out)
        out = self.bb_layer4(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        spatial = self.backbone_features(x)                    # [B, 512, 4, 4]
        feat = F.avg_pool2d(spatial, 4).view(B, 512)           # [B, 512]
        normed_img = F.normalize(self.proj(feat), p=2, dim=1)  # [B, k]
        logits = self.scale * (normed_img @ self.prototypes.T) # [B, num_classes]
        return logits


# ---------------------------------------------------------------------------
# Ensemble of Prototype Clones — inherits from Ensemble for isinstance checks
# ---------------------------------------------------------------------------

class EnsemblePrototype(Ensemble):
    """
    Wraps ensemble_size MultimodalResNet8xPrototype clones.
    Inherits from Ensemble so isinstance(model, Ensemble) checks throughout
    train.py, my_utils.py, and metrics.py pass untouched.
    """
    def __init__(self, ensemble_size: int, num_classes: int,
                 prototypes: Optional[torch.Tensor] = None, proto_dim: int = 10,
                 text_control: str = 'none'):
        nn.Module.__init__(self)
        self.subnets = nn.ModuleList([
            MultimodalResNet8xPrototype(num_classes=num_classes,
                                        prototypes=prototypes,
                                        proto_dim=proto_dim,
                                        text_control=text_control)
            for _ in range(ensemble_size)
        ])

    def forward(self, x: torch.Tensor, idx: int = -1) -> torch.Tensor:
        if idx >= 0:
            return self.subnets[idx].forward(x)           # [B, num_classes]
        results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
        return torch.stack(results, dim=1)                 # [B, E, num_classes]

    def variance(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
            return torch.var(F.softmax(torch.stack(results, dim=1), dim=-1), dim=1)

    def size(self) -> int:
        return len(self.subnets)

    def get_model_by_idx(self, idx: int) -> MultimodalResNet8xPrototype:
        return self.subnets[idx]


# ---------------------------------------------------------------------------
# STRATEGY A: Early Fusion via Concatenation + Shared MLP (Class-Identity-Bound)
# ---------------------------------------------------------------------------

class MultimodalResNet8xEarlyFusion(nn.Module):
    """
    Early fusion student model:
      1. ResNet18_8x conv backbone -> global-average-pool to 512-d feat.
      2. For each class j in [0, C-1], concatenate feat [B, 512] with prototype_j [k]:
         fused shape [B, C, 512 + k].
      3. Pass through small shared MLP: Linear(512 + k, 128) -> ReLU -> Linear(128, 1).
      4. Output logits: [B, C].
      Ties each class's logit directly to its own prototype vector (no permutation invariance).
    """
    def __init__(self, num_classes: int, prototypes: torch.Tensor, proto_dim: int = 25):
        super().__init__()
        base = ResNet18_8x(num_classes=num_classes)
        self.bb_conv1  = base.conv1
        self.bb_bn1    = base.bn1
        self.bb_layer1 = base.layer1
        self.bb_layer2 = base.layer2
        self.bb_layer3 = base.layer3
        self.bb_layer4 = base.layer4

        self.proto_dim = proto_dim
        self.num_classes = num_classes
        self.register_buffer("prototypes", prototypes)  # [num_classes, k]

        # Shared MLP operating on concatenated [512 + proto_dim] vectors
        self.mlp = nn.Sequential(
            nn.Linear(512 + proto_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )

    def backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bb_bn1(self.bb_conv1(x)))
        out = self.bb_layer1(out)
        out = self.bb_layer2(out)
        out = self.bb_layer3(out)
        out = self.bb_layer4(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        spatial = self.backbone_features(x)                    # [B, 512, 4, 4]
        feat = F.avg_pool2d(spatial, 4).view(B, 512)           # [B, 512]

        # Expand feat to [B, C, 512] and prototypes to [B, C, k]
        feat_expanded = feat.unsqueeze(1).expand(-1, self.num_classes, -1)     # [B, C, 512]
        proto_expanded = self.prototypes.unsqueeze(0).expand(B, -1, -1)        # [B, C, k]
        fused = torch.cat([feat_expanded, proto_expanded], dim=-1)             # [B, C, 512 + k]

        logits = self.mlp(fused).squeeze(-1)                                   # [B, C]
        return logits


class EnsembleEarlyFusion(Ensemble):
    """
    Wraps ensemble_size MultimodalResNet8xEarlyFusion clones.
    Inherits from Ensemble so isinstance(model, Ensemble) checks pass.
    """
    def __init__(self, ensemble_size: int, num_classes: int,
                 prototypes: torch.Tensor, proto_dim: int = 25):
        nn.Module.__init__(self)
        self.subnets = nn.ModuleList([
            MultimodalResNet8xEarlyFusion(num_classes=num_classes,
                                          prototypes=prototypes,
                                          proto_dim=proto_dim)
            for _ in range(ensemble_size)
        ])

    def forward(self, x: torch.Tensor, idx: int = -1) -> torch.Tensor:
        if idx >= 0:
            return self.subnets[idx].forward(x)
        results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
        return torch.stack(results, dim=1)

    def variance(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
            return torch.var(F.softmax(torch.stack(results, dim=1), dim=-1), dim=1)

    def size(self) -> int:
        return len(self.subnets)

    def get_model_by_idx(self, idx: int) -> MultimodalResNet8xEarlyFusion:
        return self.subnets[idx]


# ---------------------------------------------------------------------------
# STRATEGY B: Gated Fusion (Image-Only vs Semantic-Prototype Cosine Head)
# ---------------------------------------------------------------------------

class MultimodalResNet8xGatedFusion(nn.Module):
    """
    Gated fusion student model:
      1. Image-only branch: pooled feat [512] -> Linear(512, 100).
      2. Prototype branch: pooled feat [512] -> Linear(512, k) -> L2-norm -> cosine sim vs prototypes.
      3. Gate network: g(x) = sigmoid(Linear(512, 1)) in [0, 1].
      4. Logits = g(x) * img_logits + (1 - g(x)) * proto_logits.
    """
    def __init__(self, num_classes: int, prototypes: torch.Tensor, proto_dim: int = 25):
        super().__init__()
        base = ResNet18_8x(num_classes=num_classes)
        self.bb_conv1  = base.conv1
        self.bb_bn1    = base.bn1
        self.bb_layer1 = base.layer1
        self.bb_layer2 = base.layer2
        self.bb_layer3 = base.layer3
        self.bb_layer4 = base.layer4

        self.proto_dim = proto_dim
        self.num_classes = num_classes

        # Branch 1: image-only classifier
        self.img_head = nn.Linear(512, num_classes)

        # Branch 2: frozen prototype cosine-similarity classifier
        self.register_buffer("prototypes", prototypes)  # [num_classes, k]
        self.proj = nn.Linear(512, proto_dim, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)
        self.scale = nn.Parameter(torch.tensor(16.0))

        # Gate network: g(x) in [0, 1]
        self.gate = nn.Linear(512, 1)
        nn.init.zeros_(self.gate.bias)
        self.last_gate_mean = 0.5

    def backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bb_bn1(self.bb_conv1(x)))
        out = self.bb_layer1(out)
        out = self.bb_layer2(out)
        out = self.bb_layer3(out)
        out = self.bb_layer4(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        spatial = self.backbone_features(x)                    # [B, 512, 4, 4]
        feat = F.avg_pool2d(spatial, 4).view(B, 512)           # [B, 512]

        # Branch 1
        img_logits = self.img_head(feat)                       # [B, num_classes]

        # Branch 2
        normed_img = F.normalize(self.proj(feat), p=2, dim=1)  # [B, k]
        proto_logits = self.scale * (normed_img @ self.prototypes.T) # [B, num_classes]

        # Gate: g in [0, 1], shape [B, 1]
        g = torch.sigmoid(self.gate(feat))                     # [B, 1]
        self.last_gate_mean = g.detach().mean().item()

        logits = g * img_logits + (1.0 - g) * proto_logits
        return logits


class EnsembleGatedFusion(Ensemble):
    """
    Wraps ensemble_size MultimodalResNet8xGatedFusion clones.
    Inherits from Ensemble so isinstance(model, Ensemble) checks pass.
    """
    def __init__(self, ensemble_size: int, num_classes: int,
                 prototypes: torch.Tensor, proto_dim: int = 25):
        nn.Module.__init__(self)
        self.subnets = nn.ModuleList([
            MultimodalResNet8xGatedFusion(num_classes=num_classes,
                                          prototypes=prototypes,
                                          proto_dim=proto_dim)
            for _ in range(ensemble_size)
        ])

    def forward(self, x: torch.Tensor, idx: int = -1) -> torch.Tensor:
        if idx >= 0:
            return self.subnets[idx].forward(x)
        results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
        return torch.stack(results, dim=1)

    def variance(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            results = [self.subnets[i].forward(x) for i in range(len(self.subnets))]
            return torch.var(F.softmax(torch.stack(results, dim=1), dim=-1), dim=1)

    def size(self) -> int:
        return len(self.subnets)

    def get_model_by_idx(self, idx: int) -> MultimodalResNet8xGatedFusion:
        return self.subnets[idx]

    def get_mean_gate(self) -> float:
        return sum(subnet.last_gate_mean for subnet in self.subnets) / len(self.subnets)




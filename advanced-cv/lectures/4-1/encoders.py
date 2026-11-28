"""Patch encoders: an ImageNet CNN (ResNet-50) and a pathology foundation model (UNI2-h; UNI v1 as a fallback).

All take 224x224 RGB patches (the 256 px / 20x patches resized), normalized with ImageNet statistics.
"""
import timm
import torch
import torch.nn as nn

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ResNet50Trunc(nn.Module):
    """ImageNet ResNet-50 truncated after the third stage + global average pooling -> 1024-d (the CLAM baseline:
    the last stage is the most ImageNet-specific, and its 2048-d output is twice as expensive to store)."""

    def __init__(self):
        super().__init__()
        m = timm.create_model("resnet50.tv_in1k", pretrained=True)
        self.body = nn.Sequential(m.conv1, m.bn1, m.act1, m.maxpool, m.layer1, m.layer2, m.layer3)

    def forward(self, x):
        return self.body(x).mean(dim=(2, 3))


def uni2h():
    """UNI2-h (Mahmood Lab, 2025): ViT-H/14 with 8 register tokens and SwiGLU MLPs, 681M parameters, DINOv2-style
    self-supervised pretraining on 200M+ pathology patches from 350k+ slides. 1536-d [CLS] embedding.
    Gated on Hugging Face: request access with an institutional e-mail, then `huggingface-cli login`."""
    kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
              mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
              act_layer=nn.SiLU, reg_tokens=8, dynamic_img_size=True)
    return timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)


def uni():
    """UNI v1 (Chen et al., Nature Medicine 2024): ViT-L/16, 303M parameters, DINOv2 on 100M patches. 1024-d."""
    return timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True)


ENCODERS = {                    # name: (constructor, embedding dim, description)
    "resnet50": (ResNet50Trunc, 1024, "ResNet-50 (ImageNet, truncated after stage 3)"),
    "uni2h": (uni2h, 1536, "UNI2-h (ViT-H/14, pathology SSL)"),
    "uni": (uni, 1024, "UNI (ViT-L/16, pathology SSL)"),
}


def create_encoder(name, device="cuda"):
    ctor, dim, _ = ENCODERS[name]
    return ctor().eval().to(device), dim


def available_encoders(names):
    """Encoders whose weights can be downloaded with the current Hugging Face credentials."""
    from huggingface_hub import hf_hub_download

    ok = []
    for n in names:
        repo = {"uni2h": "MahmoodLab/UNI2-h", "uni": "MahmoodLab/UNI"}.get(n)
        try:
            if repo:
                hf_hub_download(repo, "config.json")
            ok.append(n)
        except Exception as e:                                         # GatedRepoError: no access yet
            print(f"[encoders] {n}: not available ({type(e).__name__})")
    return ok


@torch.no_grad()
def encode(models, x):
    """x: uint8 (B, 3, 224, 224) on the device -> {name: float32 (B, D)}; bf16 autocast."""
    x = x.float().div_(255)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return {n: m(x).float() for n, m in models.items()}

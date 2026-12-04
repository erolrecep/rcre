#!/usr/bin/env python3
"""
RCRE Multi-Tier Text-to-Image Training & Parity Export Pipeline (Apple Silicon MPS / CUDA / CPU)

Trains three real, compact, domain-specialized Text-to-Image diffusion models whose
architectures are exact mathematical mirrors of RCRE's C23 engine (src/gen/text_dit.c):
  - Tier 1: 32x32 RGB Pixel-Space RCRE_TextDiT  (Compositional Geometric Scenes)
  - Tier 2: 32x32 RGB Pixel-Space RCRE_TextDiT  (32x32 Pixel-Art RPG & Retro Sprites)
  - Tier 3: 64x64 RGB Latent Diffusion          (RCRE_SpatialVAE 4x16x16 + Latent RCRE_TextDiT)

Outputs flat float32 weight dumps, parity reference vectors, JSON configs/vocabs, and
sample preview grids for visual verification prior to C23 RGQ1 Q8_0 quantization.
"""

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact RCRE C23 Mirror: Cosine Schedule, RCRETextDiT, RCRESpatialVAE
# =============================================================================

def rcre_cosine_schedule(num_steps: int = 200):
    """Exact bit-for-bit mirror of rcre_diff_schedule_create(RCRE_DIFF_SCHED_COSINE)."""
    s = 0.008
    pi = 3.14159265358979323846

    def f(t):
        frac = (float(t) / float(num_steps) + s) / (1.0 + s)
        c = math.cos(frac * (pi * 0.5))
        return np.float32(c * c)

    f0 = f(0)
    ab_prev = np.float32(1.0)
    betas = np.zeros(num_steps, dtype=np.float32)
    for t in range(num_steps):
        ab_next = np.float32(f(t + 1) / f0)
        b = np.float32(1.0 - float(ab_next) / float(ab_prev))
        b = np.float32(min(max(float(b), 1e-4), 0.999))
        betas[t] = b
        ab_prev = ab_next

    alphas = (1.0 - betas).astype(np.float32)
    alpha_bar = np.zeros(num_steps, dtype=np.float32)
    prod = 1.0
    for t in range(num_steps):
        prod *= float(alphas[t])
        alpha_bar[t] = np.float32(prod)
    return betas, alphas, alpha_bar


def rcre_sinusoidal_timestep_embed(timesteps: torch.Tensor, embed_dim: int) -> torch.Tensor:
    """Exact mirror of rcre_sinusoidal_timestep_embed."""
    half = embed_dim // 2
    log_max = math.log(10000.0)
    k = torch.arange(half, device=timesteps.device, dtype=torch.float32)
    freqs = torch.exp(-log_max * k / float(half))
    angles = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def rcre_gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class RCREDiTBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.ada = nn.Linear(embed_dim, 6 * embed_dim)
        self.wq = nn.Linear(embed_dim, embed_dim)
        self.wk = nn.Linear(embed_dim, embed_dim)
        self.wv = nn.Linear(embed_dim, embed_dim)
        self.wo = nn.Linear(embed_dim, embed_dim)
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, embed_dim)

        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def _mhsa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, T, C = q.shape
        H, D = self.num_heads, self.head_dim
        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
        att = F.softmax(att, dim=-1)
        out = torch.matmul(att, v)
        return out.transpose(1, 2).contiguous().view(B, T, C)

    def forward(self, x: torch.Tensor, c_act: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(c_act).chunk(6, dim=-1)
        h1 = F.layer_norm(x, (self.embed_dim,), eps=1e-5)
        h1 = h1 * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        a = self._mhsa(self.wq(h1), self.wk(h1), self.wv(h1))
        x = x + self.wo(a) * gate_msa.unsqueeze(1)

        h2 = F.layer_norm(x, (self.embed_dim,), eps=1e-5)
        h2 = h2 * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        mlp = self.fc2(rcre_gelu(self.fc1(h2)))
        x = x + mlp * gate_mlp.unsqueeze(1)
        return x


class RCRETextDiT(nn.Module):
    """Exact PyTorch mirror of RCRE_TextDiT in src/gen/text_dit.c."""

    def __init__(self, in_channels: int, height: int, width: int, patch_size: int,
                 embed_dim: int, num_heads: int, num_layers: int, mlp_dim: int,
                 vocab_size: int, max_tokens: int):
        super().__init__()
        self.cfg = dict(
            in_channels=in_channels, height=height, width=width, patch_size=patch_size,
            embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers, mlp_dim=mlp_dim,
            vocab_size=vocab_size, max_tokens=max_tokens,
        )
        self.gh = height // patch_size
        self.gw = width // patch_size
        self.num_patches = self.gh * self.gw
        self.patch_dim = in_channels * patch_size * patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Patch embedder
        self.patch_proj = nn.Linear(self.patch_dim, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(self.num_patches, embed_dim) * 0.02)

        # Timestep MLP
        self.time_fc1 = nn.Linear(embed_dim, embed_dim)
        self.time_fc2 = nn.Linear(embed_dim, embed_dim)

        # 1-layer Sequence-Aware Transformer Text Encoder
        self.txt_tok_emb = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.txt_tok_emb.weight, std=0.02)
        self.txt_pos_emb = nn.Parameter(torch.randn(max_tokens, embed_dim) * 0.02)
        self.txt_ln1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.txt_wq = nn.Linear(embed_dim, embed_dim)
        self.txt_wk = nn.Linear(embed_dim, embed_dim)
        self.txt_wv = nn.Linear(embed_dim, embed_dim)
        self.txt_wo = nn.Linear(embed_dim, embed_dim)
        self.txt_ln2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.txt_fc1 = nn.Linear(embed_dim, mlp_dim)
        self.txt_fc2 = nn.Linear(mlp_dim, embed_dim)
        self.txt_ln_f = nn.LayerNorm(embed_dim, eps=1e-5)
        self.txt_proj1 = nn.Linear(embed_dim, embed_dim)
        self.txt_proj2 = nn.Linear(embed_dim, embed_dim)

        # DiT Blocks
        self.blocks = nn.ModuleList([
            RCREDiTBlock(embed_dim, num_heads, mlp_dim) for _ in range(num_layers)
        ])

        # Final AdaLN-Zero + linear unpatchify
        self.final_ada = nn.Linear(embed_dim, 2 * embed_dim)
        self.final_proj = nn.Linear(embed_dim, self.patch_dim)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def encode_text(self, token_ids: torch.Tensor) -> torch.Tensor:
        h = self.txt_tok_emb(token_ids) + self.txt_pos_emb.unsqueeze(0)
        h1 = self.txt_ln1(h)
        B, L, C = h1.shape
        H, D = self.num_heads, self.head_dim
        q = self.txt_wq(h1).view(B, L, H, D).transpose(1, 2)
        k = self.txt_wk(h1).view(B, L, H, D).transpose(1, 2)
        v = self.txt_wv(h1).view(B, L, H, D).transpose(1, 2)
        att = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(D)), dim=-1)
        a = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, L, C)
        h = h + self.txt_wo(a)

        h2 = self.txt_ln2(h)
        h = h + self.txt_fc2(rcre_gelu(self.txt_fc1(h2)))
        h = self.txt_ln_f(h)
        pooled = h.mean(dim=1)
        return self.txt_proj2(F.silu(self.txt_proj1(pooled)))

    def forward_with_cond(self, x_t: torch.Tensor, timesteps: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
        N, C_in, H, W = x_t.shape
        P = self.cfg["patch_size"]
        # Patchify matching rcre_autograd_patchify
        x = x_t.reshape(N, C_in, self.gh, P, self.gw, P).permute(0, 2, 4, 1, 3, 5).reshape(N, self.num_patches, self.patch_dim)
        x = self.patch_proj(x) + self.pos_emb.unsqueeze(0)

        t_emb = rcre_sinusoidal_timestep_embed(timesteps, self.embed_dim)
        t_emb = self.time_fc2(F.silu(self.time_fc1(t_emb)))
        c_act = F.silu(t_emb + txt_emb)

        for blk in self.blocks:
            x = blk(x, c_act)

        shift_f, scale_f = self.final_ada(c_act).chunk(2, dim=-1)
        hf = F.layer_norm(x, (self.embed_dim,), eps=1e-5)
        hf = hf * (1.0 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1)
        patches = self.final_proj(hf)
        # Unpatchify matching rcre_autograd_unpatchify
        out = patches.reshape(N, self.gh, self.gw, C_in, P, P).permute(0, 3, 1, 4, 2, 5).reshape(N, C_in, H, W)
        return out

    def forward(self, x_t: torch.Tensor, timesteps: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        txt_emb = self.encode_text(token_ids)
        return self.forward_with_cond(x_t, timesteps, txt_emb)

    def export_rcre_tensors(self):
        """Returns flat list of numpy float32 arrays in exact rcre_textdit_params() order."""
        def lin(m):
            return [m.weight.detach().cpu().float().T.contiguous().numpy(),
                    m.bias.detach().cpu().float().contiguous().numpy()]

        def ln(m):
            return [m.weight.detach().cpu().float().contiguous().numpy(),
                    m.bias.detach().cpu().float().contiguous().numpy()]

        out = []
        out += lin(self.patch_proj)
        out.append(self.pos_emb.detach().cpu().float().contiguous().numpy())
        out += lin(self.time_fc1)
        out += lin(self.time_fc2)

        out.append(self.txt_tok_emb.weight.detach().cpu().float().contiguous().numpy())
        out.append(self.txt_pos_emb.detach().cpu().float().contiguous().numpy())
        out += ln(self.txt_ln1)
        out += lin(self.txt_wq)
        out += lin(self.txt_wk)
        out += lin(self.txt_wv)
        out += lin(self.txt_wo)
        out += ln(self.txt_ln2)
        out += lin(self.txt_fc1)
        out += lin(self.txt_fc2)
        out += ln(self.txt_ln_f)
        out += lin(self.txt_proj1)
        out += lin(self.txt_proj2)

        for blk in self.blocks:
            out += lin(blk.ada)
            out += lin(blk.wq)
            out += lin(blk.wk)
            out += lin(blk.wv)
            out += lin(blk.wo)
            out += lin(blk.fc1)
            out += lin(blk.fc2)

        out += lin(self.final_ada)
        out += lin(self.final_proj)
        return out


class RCRESpatialVAE(nn.Module):
    """Exact PyTorch mirror of RCRE_SpatialVAE in src/gen/text_dit.c."""

    def __init__(self, in_channels: int = 3, height: int = 64, width: int = 64,
                 base_channels: int = 32, latent_channels: int = 4, latent_scale: float = 1.0):
        super().__init__()
        self.cfg = dict(
            in_channels=in_channels, height=height, width=width,
            base_channels=base_channels, latent_channels=latent_channels,
            latent_scale=float(latent_scale),
        )
        C, C2, Z = base_channels, base_channels * 2, latent_channels

        self.enc_conv1 = nn.Conv2d(in_channels, C, 3, stride=2, padding=1)
        self.enc_conv2 = nn.Conv2d(C, C2, 3, stride=2, padding=1)
        self.enc_res1 = nn.Conv2d(C2, C2, 3, stride=1, padding=1)
        self.enc_mu = nn.Conv2d(C2, Z, 3, stride=1, padding=1)
        self.enc_lv = nn.Conv2d(C2, Z, 3, stride=1, padding=1)

        self.dec_in = nn.Conv2d(Z, C2, 3, stride=1, padding=1)
        self.dec_res1 = nn.Conv2d(C2, C2, 3, stride=1, padding=1)
        self.dec_up1 = nn.Conv2d(C2, C, 3, stride=1, padding=1)
        self.dec_res2 = nn.Conv2d(C, C, 3, stride=1, padding=1)
        self.dec_up2 = nn.Conv2d(C, C, 3, stride=1, padding=1)
        self.dec_out = nn.Conv2d(C, in_channels, 3, stride=1, padding=1)

    def encode(self, x: torch.Tensor):
        h = F.silu(self.enc_conv1(x))
        h = F.silu(self.enc_conv2(h))
        h = h + F.silu(self.enc_res1(h))
        return self.enc_mu(h), self.enc_lv(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        ls = self.cfg["latent_scale"]
        z_in = z / ls if abs(ls - 1.0) > 1e-6 else z
        h = F.silu(self.dec_in(z_in))
        h = h + F.silu(self.dec_res1(h))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = F.silu(self.dec_up1(h))
        h = h + F.silu(self.dec_res2(h))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = F.silu(self.dec_up2(h))
        return torch.tanh(self.dec_out(h))

    def export_rcre_tensors(self):
        convs = [
            self.enc_conv1, self.enc_conv2, self.enc_res1, self.enc_mu, self.enc_lv,
            self.dec_in, self.dec_res1, self.dec_up1, self.dec_res2, self.dec_up2, self.dec_out,
        ]
        out = []
        for m in convs:
            out.append(m.weight.detach().cpu().float().contiguous().numpy())
            out.append(m.bias.detach().cpu().float().contiguous().numpy())
        return out


# =============================================================================
# 2. Tokenization & Dataset Generators for All 3 Tiers
# =============================================================================

def build_vocab(words):
    vocab = {"<pad>": 0}
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    return vocab


def encode_prompt(prompt: str, vocab: dict, max_tokens: int) -> np.ndarray:
    ids = np.zeros(max_tokens, dtype=np.int64)
    toks = prompt.lower().replace(",", " ").replace("-", " ").split()
    pos = 0
    for w in toks:
        if w in vocab and pos < max_tokens:
            ids[pos] = vocab[w]
            pos += 1
    return ids


# --- Tier 1: Compositional 32x32 RGB Geometric Scenes ---

T1_COLORS = {
    "red":    (238, 62, 72),
    "blue":   (56, 132, 245),
    "green":  (46, 204, 113),
    "yellow": (250, 214, 58),
    "purple": (168, 85, 247),
    "orange": (251, 146, 60),
    "cyan":   (34, 211, 238),
    "pink":   (244, 114, 182),
    "white":  (242, 246, 252),
    "gold":   (245, 185, 42),
}
T1_SHAPES = ["circle", "square", "triangle", "star", "ring", "diamond", "heart", "cross", "moon", "hexagon"]
T1_SIZES = {"small": 8.0, "medium": 12.5, "large": 17.0}
T1_POSITIONS = {
    "center":       (32.0, 32.0),
    "top left":     (18.0, 18.0),
    "top right":    (46.0, 18.0),
    "bottom left":  (18.0, 46.0),
    "bottom right": (46.0, 46.0),
}
T1_BGS = ["black", "navy", "sky", "sunset", "forest", "grid"]
T1_VOCAB = build_vocab(
    list(T1_COLORS.keys()) + T1_SHAPES + list(T1_SIZES.keys()) +
    ["center", "top", "bottom", "left", "right", "on", "and", "background"] + T1_BGS
)


def _draw_t1_bg(bg_name: str) -> Image.Image:
    S = 64
    arr = np.zeros((S, S, 3), dtype=np.uint8)
    y = np.linspace(0.0, 1.0, S)[:, None]
    if bg_name == "black":
        arr[:] = (12, 14, 22)
    elif bg_name == "navy":
        c0 = np.array([10, 18, 48])
        c1 = np.array([22, 36, 82])
        arr[:] = np.clip(c0 * (1 - y) + c1 * y, 0, 255).astype(np.uint8)
    elif bg_name == "sky":
        c0 = np.array([52, 138, 225])
        c1 = np.array([150, 212, 252])
        arr[:] = np.clip(c0 * (1 - y) + c1 * y, 0, 255).astype(np.uint8)
    elif bg_name == "sunset":
        c0 = np.array([58, 24, 96])
        c1 = np.array([235, 98, 62])
        arr[:] = np.clip(c0 * (1 - y) + c1 * y, 0, 255).astype(np.uint8)
    elif bg_name == "forest":
        c0 = np.array([14, 46, 36])
        c1 = np.array([26, 78, 52])
        arr[:] = np.clip(c0 * (1 - y) + c1 * y, 0, 255).astype(np.uint8)
    else:  # grid
        arr[:] = (22, 28, 42)
        arr[::8, :, :] = (46, 58, 84)
        arr[:, ::8, :] = (46, 58, 84)
    return Image.fromarray(arr, mode="RGB")


def _draw_t1_shape(draw: ImageDraw.ImageDraw, shape: str, cx: float, cy: float, r: float, color: tuple, bg_col: tuple):
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape == "square":
        draw.rectangle([cx - r * 0.9, cy - r * 0.9, cx + r * 0.9, cy + r * 0.9], fill=color)
    elif shape == "triangle":
        pts = [(cx, cy - r * 1.1), (cx - r, cy + r * 0.85), (cx + r, cy + r * 0.85)]
        draw.polygon(pts, fill=color)
    elif shape == "diamond":
        pts = [(cx, cy - r * 1.1), (cx + r * 0.9, cy), (cx, cy + r * 1.1), (cx - r * 0.9, cy)]
        draw.polygon(pts, fill=color)
    elif shape == "hexagon":
        pts = [(cx + r * math.cos(i * math.pi / 3.0), cy + r * math.sin(i * math.pi / 3.0)) for i in range(6)]
        draw.polygon(pts, fill=color)
    elif shape == "star":
        pts = []
        for i in range(10):
            ang = -math.pi / 2.0 + i * math.pi / 5.0
            rad = r * 1.12 if (i % 2 == 0) else r * 0.48
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        draw.polygon(pts, fill=color)
    elif shape == "ring":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        ri = r * 0.52
        draw.ellipse([cx - ri, cy - ri, cx + ri, cy + ri], fill=bg_col)
    elif shape == "cross":
        t = r * 0.36
        draw.rectangle([cx - t, cy - r, cx + t, cy + r], fill=color)
        draw.rectangle([cx - r, cy - t, cx + r, cy + t], fill=color)
    elif shape == "moon":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        draw.ellipse([cx - r * 0.35, cy - r * 1.05, cx + r * 1.25, cy + r * 0.85], fill=bg_col)
    elif shape == "heart":
        hr = r * 0.56
        draw.ellipse([cx - r * 0.95, cy - r * 0.75, cx + r * 0.08, cy + r * 0.28], fill=color)
        draw.ellipse([cx - r * 0.08, cy - r * 0.75, cx + r * 0.95, cy + r * 0.28], fill=color)
        draw.polygon([(cx - r * 0.92, cy - r * 0.05), (cx + r * 0.92, cy - r * 0.05), (cx, cy + r * 1.02)], fill=color)


def generate_tier1_dataset(num_samples: int, seed: int = 101):
    rng = random.Random(seed)
    imgs = np.zeros((num_samples, 3, 32, 32), dtype=np.float32)
    toks = np.zeros((num_samples, 16), dtype=np.int64)
    color_names = list(T1_COLORS.keys())
    size_names = list(T1_SIZES.keys())
    pos_names = list(T1_POSITIONS.keys())
    pair_positions = [("top left", "bottom right"), ("top right", "bottom left"), ("top left", "top right"), ("bottom left", "bottom right")]

    for i in range(num_samples):
        bg = rng.choice(T1_BGS)
        im = _draw_t1_bg(bg)
        bg_mid = tuple(int(v) for v in np.array(im)[32, 32])
        draw = ImageDraw.Draw(im)

        if rng.random() < 0.65:
            col = rng.choice(color_names)
            shp = rng.choice(T1_SHAPES)
            sz = rng.choice(size_names)
            pos = rng.choice(pos_names)
            cx, cy = T1_POSITIONS[pos]
            cx += rng.uniform(-2.0, 2.0)
            cy += rng.uniform(-2.0, 2.0)
            r = T1_SIZES[sz] * rng.uniform(0.92, 1.08)
            rgb = tuple(int(np.clip(c + rng.randint(-12, 12), 0, 255)) for c in T1_COLORS[col])
            _draw_t1_shape(draw, shp, cx, cy, r, rgb, bg_mid)
            prompt = f"{sz} {col} {shp} {pos} on {bg}"
        else:
            p1, p2 = rng.choice(pair_positions)
            c1, c2 = rng.sample(color_names, 2)
            s1, s2 = rng.choice(T1_SHAPES), rng.choice(T1_SHAPES)
            for p, c, s in [(p1, c1, s1), (p2, c2, s2)]:
                cx, cy = T1_POSITIONS[p]
                cx += rng.uniform(-1.5, 1.5)
                cy += rng.uniform(-1.5, 1.5)
                r = rng.uniform(9.5, 11.8)
                rgb = tuple(int(np.clip(v + rng.randint(-10, 10), 0, 255)) for v in T1_COLORS[c])
                _draw_t1_shape(draw, s, cx, cy, r, rgb, bg_mid)
            prompt = f"{c1} {s1} {p1} and {c2} {s2} {p2} on {bg}"

        im32 = im.resize((32, 32), Image.Resampling.LANCZOS)
        arr = np.asarray(im32, dtype=np.float32) / 127.5 - 1.0
        imgs[i] = arr.transpose(2, 0, 1)
        toks[i] = encode_prompt(prompt, T1_VOCAB, 16)
    return imgs, toks


# --- Tier 2: 32x32 Pixel-Art RPG & Retro Sprites ---
# Legend: '.' transparent, 'O' outline, 'M' main color, 'H' highlight, 'S' shade,
#         'A' accent (gold/glow), 'W' white/eye, 'D' dark metal/wood

T2_SPRITE_GRIDS = {
    "knight": [
        "......OOOO......",
        ".....OAAAAO.....",
        "....OOMMMMOO....",
        "....OMHMMMMO....",
        "....OOWOOWOO....",
        "....OMMMMMMO....",
        ".....OSSSSO.....",
        "...OOMMMMMMOO...",
        "..OMHMAAAAHMHO..",
        "..OMSMMMMMMSMO..",
        "..OOOMMMMMMOOO..",
        "....OOMMMMOO....",
        "....OMSOOSMO....",
        "....OMSOOSMO....",
        "...OODDOODDOO...",
        "...OOOO..OOOO...",
    ],
    "wizard": [
        ".......OO.......",
        "......OMHO......",
        ".....OMMMMO.....",
        "....OMMMMMMO....",
        "..OOOMMMMMMOOO..",
        ".OMMMAAAAAMMMMO.",
        "..OOOOWOOWOOOO..",
        "....OOWWWWOO....",
        "....OOWWWWOO....",
        "...OOMMMMMMOO...",
        "..OMHMAAAAMHMO..",
        "..OMMMMMMMMMMO..",
        "..OOMMMMMMMMOO..",
        "...OMMMMMMMMO...",
        "...OOSSSSSSOO...",
        "....OOOOOOOO....",
    ],
    "robot": [
        ".......OO.......",
        "......OAAO......",
        ".......OO.......",
        "...OOOOOOOOOO...",
        "..OMHHHHHHHHMO..",
        "..OMOWWOOWWOM...",
        "..OMOWAOOWAWMO..",
        "..OMMMMMMMMMMO..",
        "..OOSDDDDDDSOO..",
        "...OOMMMMMMOO...",
        ".OOOMMAAAAMMOOO.",
        ".OMOMMMMMMMMOMO.",
        ".OOOMMMMMMMMOOO.",
        "....OMSOOSMO....",
        "...OODDOODDOO...",
        "...OOOO..OOOO...",
    ],
    "dragon": [
        "....OO....OO....",
        "...OAAO..OAAO...",
        "..OOMMOOOOOMMO..",
        "..OMHMOOOOOMHO..",
        ".OMMMMWOOWMMMMO.",
        ".OMMMMMMMMMMMMO.",
        "..OOMMAAAAAMOO..",
        ".OOMMMMMMMMMMOO.",
        "OMHMMMMMMMMMMHMO",
        "OMSMMAAMMAAMMSMO",
        ".OOMMAAAAAAMMOO.",
        "..OOMMMMMMMMOO..",
        "...OMSMMMMSMO...",
        "..OOMSO..OSMOO..",
        "..OOOO....OOOO..",
        "................",
    ],
    "cat": [
        "..OO........OO..",
        ".OMMO......OMMO.",
        ".OMHMO....OMHMO.",
        ".OMMMOOOOOOMMMO.",
        ".OMMMMMMMMMMMMO.",
        ".OMMWOOMMOOWMMO.",
        ".OMMOOOMMOOOMMO.",
        ".OMMMMMAAAMMMMO.",
        "..OMMMMMMMMMMO..",
        "...OOMMMMMMOO...",
        "..OMHMMMMMMHMO..",
        "..OMMMMMMMMMMO..",
        "..OMMMMMMMMSMO..",
        "..OOMSOOOSMOOM..",
        "...OOO....OOO...",
        "................",
    ],
    "ghost": [
        ".....OOOOOO.....",
        "...OOMHHHHMOO...",
        "..OMHHMMMMHHMO..",
        "..OMMMMMMMMMMO..",
        ".OMMMOOMMOOMMMO.",
        ".OMMMOWMMWOMMMO.",
        ".OMMMMMMMMMMMMO.",
        ".OMMMMOAAOMMMMO.",
        ".OMMMMMMMMMMMMO.",
        ".OMHMMMMMMMMHMO.",
        ".OMMMMMMMMMMMMO.",
        ".OMMSMMMMMMSMMO.",
        ".OMSOOMMMOOSMO..",
        ".OO..OOMOO..OO..",
        "......OOO.......",
        "................",
    ],
    "rocket": [
        ".......OO.......",
        "......OMHO......",
        ".....OMHHMO.....",
        "....OMMMMMMO....",
        "....OMOWWOM.....",
        "....OMOWWOM.....",
        "....OMMMMMMO....",
        "...OOMMMMMMOO...",
        "..OMHMMMMMMHMO..",
        ".OMSMMMMMMMMSMO.",
        ".OOMMMMMMMMMMOO.",
        "..OODDDDDDDDOO..",
        "....OOAAAAOO....",
        ".....OAAAAO.....",
        "......OAAO......",
        ".......OO.......",
    ],
    "sword": [
        "............OO..",
        "...........OWWO.",
        "..........OWHWO.",
        ".........OWHMO..",
        "........OWHMO...",
        ".......OWHMO....",
        "......OWHMO.....",
        ".....OWHMO......",
        "..OOOWHMO.......",
        ".OAAAHMO........",
        "..OAAAO.........",
        "...ODAAO........",
        "..ODDOAAO.......",
        ".OAAO..OO.......",
        ".OOO............",
        "................",
    ],
    "potion": [
        ".....OOOOOO.....",
        ".....ODDDDO.....",
        "......ODDO......",
        ".....OOWWOO.....",
        "....OWWWWWWO....",
        "...OWWMMMMWWO...",
        "..OWWMMMMMMWWO..",
        "..OWMHMMMMMMWO..",
        "..OWMHMMMMMMWO..",
        "..OWMMMMMMMMWO..",
        "..OWMMMSSMMMWO..",
        "..OWMMMMMMMMWO..",
        "...OWSSSSSSWO...",
        "....OOWWWWOO....",
        "......OOOO......",
        "................",
    ],
    "crown": [
        "................",
        "................",
        ".OO....OO....OO.",
        "OAAO..OAAO..OAAO",
        "OMMO..OMMO..OMMO",
        "OMHMOOMHHMOOMHMO",
        "OMMMMMMMMMMMMMMO",
        "OMMMAAAMMAAAMMMO",
        "OMMMMAAMMMAAMMMO",
        "OMMMMMMMMMMMMMMO",
        "OSSSSSSSSSSSSSSO",
        "OAAAAAAAAAAAAAAO",
        ".OOOOOOOOOOOOOO.",
        "................",
        "................",
        "................",
    ],
    "castle": [
        ".OO..OO..OO..OO.",
        ".OM..OM..OM..OM.",
        ".OOMMOOMMOOMMOO.",
        ".OMHMMMMMMMMHMO.",
        ".OMMMMMMMMMMMMO.",
        "..OOMMMMMMMMOO..",
        "..OMMOWOOWOMMO..",
        "..OMMOWOOWOMMO..",
        "..OMMMMMMMMMMO..",
        ".OOMMMMMMMMMMOO.",
        ".OMMMMOODOMMMMO.",
        ".OMMMMODDOMMMMO.",
        ".OMMMMODDOMMMMO.",
        ".OSSSSODDOSSSSO.",
        ".OOOOOOOOOOOOOO.",
        "................",
    ],
    "tree": [
        ".....OOOOOO.....",
        "...OOMHHHHMOO...",
        "..OMHHMMMMHHMO..",
        ".OMHMMMMMMMMHMO.",
        ".OMMMMMMMMMMMMO.",
        ".OMMMHMMMMHMMMO.",
        ".OMMMMMMMMMMMMO.",
        "..OMMMMMMMMMMO..",
        "...OOMSSSSMOO...",
        ".....OODDOO.....",
        "......ODDO......",
        "......ODDO......",
        ".....OODDOO.....",
        "....ODDDDDDO....",
        "....OOOOOOOO....",
        "................",
    ],
    "flower": [
        ".....OOOOOO.....",
        "....OMHHHHMO....",
        "..OOMMMMMMMMOO..",
        ".OMHHMOAAOMHHMO.",
        ".OMMMOAAAAOMMMO.",
        ".OMMMOAAAAOMMMO.",
        "..OOMMOAAOMMOO..",
        "....OMMMMMMO....",
        ".....OOOOOO.....",
        ".......OO.......",
        "....OOODDOOO....",
        "...OSSDDOSSSO...",
        "....OOODDOOO....",
        "......ODDO......",
        "......ODDO......",
        "......OOOO......",
    ],
    "mushroom": [
        "....OOOOOOOO....",
        "..OOMMMMMMMMOO..",
        ".OMMWWMMMMWWMMO.",
        ".OMMWWMMMMWWMMO.",
        "OMMMMMMWWMMMMMMO",
        "OMHMMMMWWMMMMHMO",
        "OMMMMMMMMMMMMMMO",
        ".OSSSSSSSSSSSSO.",
        "..OOWWWWWWWWOO..",
        "....OWWWWWWO....",
        "....OWWWWWWO....",
        "....OWWWWWWO....",
        "....OWWSSWWO....",
        "....OOWWWWOO....",
        ".....OOOOOO.....",
        "................",
    ],
    "gem": [
        ".....OOOOOO.....",
        "....OMHHHHMO....",
        "...OMHHWWWHMO...",
        "..OMHHWMMWHHMO..",
        ".OMHMMMMMMMMHMO.",
        ".OMMMMMMMMMMMMO.",
        ".OMHMMMMMMMMHMO.",
        "..OMMMMMMMMMMO..",
        "...OMMMMMMMMO...",
        "....OMMMMMMO....",
        ".....OMSSMO.....",
        "......OMMO......",
        ".......OO.......",
        "................",
        "................",
        "................",
    ],
    "planet": [
        "................",
        ".....OOOOOO.....",
        "...OOMHHHHMOO...",
        "..OMHHMMMMMMMO..",
        "..OMMMMMMMMMMO..",
        ".OOMMMMMMMMMMOO.",
        "OAAOMMMMMMMMOAAO",
        "OAAAOMMMMMMOAAAO",
        ".OAAAOOOOOOAAAO.",
        "..OOAAAAAAAAOO..",
        "..OMMMMMMMMMMO..",
        "...OOMSSSSMOO...",
        ".....OOOOOO.....",
        "................",
        "................",
        "................",
    ],
}

T2_PALETTES = {
    "red":    ((228, 56, 68),  (255, 134, 134), (146, 24, 38),  (255, 214, 72)),
    "blue":   ((54, 132, 242), (140, 202, 255), (24, 64, 152),  (255, 222, 88)),
    "green":  ((44, 198, 108), (132, 246, 174), (20, 112, 62),  (255, 224, 92)),
    "yellow": ((246, 198, 44), (255, 240, 148), (168, 118, 16), (255, 112, 68)),
    "purple": ((162, 78, 244), (218, 162, 255), (88, 32, 156),  (82, 236, 248)),
    "cyan":   ((32, 208, 236), (148, 244, 255), (14, 112, 148), (255, 114, 204)),
    "pink":   ((242, 102, 174),(255, 182, 222), (154, 42, 104), (255, 232, 112)),
    "orange": ((248, 134, 44), (255, 202, 128), (162, 64, 16),  (255, 238, 92)),
}
T2_BACKDROPS = ["dark", "starry", "sky", "dungeon"]
T2_VOCAB = build_vocab(
    list(T2_SPRITE_GRIDS.keys()) + list(T2_PALETTES.keys()) + T2_BACKDROPS + ["glowing", "pixel", "retro"]
)


def _render_t2_sprite(sprite_name: str, pal_name: str, bg_name: str, glowing: bool, rng: random.Random) -> np.ndarray:
    grid = T2_SPRITE_GRIDS[sprite_name]
    main, hi, sh, acc = T2_PALETTES[pal_name]
    # Slight color jitter for generalization
    def jit(c):
        return tuple(int(np.clip(v + rng.randint(-10, 10), 0, 255)) for v in c)

    cmap = {
        "O": (16, 16, 26),
        "M": jit(main),
        "H": jit(hi),
        "S": jit(sh),
        "A": jit(acc),
        "W": (244, 248, 255),
        "D": (96, 76, 62),
    }

    canvas = np.zeros((32, 32, 3), dtype=np.uint8)
    y = np.linspace(0, 1, 32)[:, None]
    if bg_name == "dark":
        canvas[:] = (14, 16, 26)
    elif bg_name == "starry":
        canvas[:] = np.clip(np.array([10, 14, 36]) * (1 - y) + np.array([22, 26, 62]) * y, 0, 255).astype(np.uint8)
        for _ in range(12):
            sx, sy = rng.randint(0, 31), rng.randint(0, 31)
            canvas[sy, sx] = (230, 238, 255)
    elif bg_name == "sky":
        canvas[:] = np.clip(np.array([70, 154, 238]) * (1 - y) + np.array([170, 224, 255]) * y, 0, 255).astype(np.uint8)
    else:  # dungeon
        canvas[:] = (36, 32, 44)
        canvas[::8, :, :] = (24, 20, 30)
        canvas[:, ::8, :] = (24, 20, 30)

    if glowing:
        yy, xx = np.mgrid[0:32, 0:32]
        dist = np.sqrt((xx - 15.5) ** 2 + (yy - 15.5) ** 2)
        glow = np.clip(1.0 - dist / 16.0, 0.0, 1.0) ** 2 * 0.55
        gc = np.array(acc, dtype=np.float32)
        canvas = np.clip(canvas.astype(np.float32) * (1.0 - glow[..., None]) + gc * glow[..., None], 0, 255).astype(np.uint8)

    dx = rng.randint(-1, 1)
    dy = rng.randint(-1, 1)
    for r in range(16):
        row = grid[r]
        for c in range(min(16, len(row))):
            ch = row[c]
            if ch in cmap:
                y0, x0 = r * 2 + dy, c * 2 + dx
                for py in range(2):
                    for px in range(2):
                        ny, nx = y0 + py, x0 + px
                        if 0 <= ny < 32 and 0 <= nx < 32:
                            canvas[ny, nx] = cmap[ch]
    return canvas


def generate_tier2_dataset(num_samples: int, seed: int = 202):
    rng = random.Random(seed)
    imgs = np.zeros((num_samples, 3, 32, 32), dtype=np.float32)
    toks = np.zeros((num_samples, 12), dtype=np.int64)
    sprites = list(T2_SPRITE_GRIDS.keys())
    pals = list(T2_PALETTES.keys())

    for i in range(num_samples):
        sp = rng.choice(sprites)
        pl = rng.choice(pals)
        bg = rng.choice(T2_BACKDROPS)
        glow = rng.random() < 0.35
        arr = _render_t2_sprite(sp, pl, bg, glow, rng)
        imgs[i] = (arr.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)
        prompt = f"{pl} {sp} glowing {bg}" if glow else f"{pl} {sp} {bg}"
        toks[i] = encode_prompt(prompt, T2_VOCAB, 12)
    return imgs, toks


# --- Tier 3: 64x64 Continuous Painterly Landscapes & Cosmic Scenes (Latent Diffusion) ---

T3_SCENES = ["sunset", "mountain", "ocean", "aurora", "galaxy", "forest", "desert", "city", "lake", "volcano"]
T3_MOODS = {
    "golden":   ((42, 24, 68),  (248, 168, 62), (255, 224, 124), (48, 30, 38)),
    "crimson":  ((34, 12, 42),  (228, 56, 72),  (255, 148, 96),  (42, 16, 26)),
    "violet":   ((18, 12, 54),  (138, 62, 224), (236, 134, 248), (28, 16, 48)),
    "cyan":     ((10, 28, 66),  (32, 186, 232), (168, 244, 255), (14, 36, 56)),
    "emerald":  ((8, 32, 42),   (36, 198, 132), (142, 255, 198), (12, 38, 30)),
    "neon":     ((12, 8, 34),   (224, 48, 178), (42, 236, 248),  (16, 14, 32)),
    "pastel":   ((112, 148, 236),(248, 176, 196),(255, 232, 186),(74, 82, 114)),
    "midnight": ((6, 10, 28),   (24, 48, 98),   (156, 198, 255), (10, 16, 30)),
}
T3_ACCENTS = ["sun", "moon", "stars", "planet", "clouds", "rainbow"]
T3_VOCAB = build_vocab(T3_SCENES + list(T3_MOODS.keys()) + T3_ACCENTS + ["landscape", "sky", "night", "with", "over"])


def _render_t3_scene(scene: str, mood: str, accent: str, rng: random.Random) -> np.ndarray:
    S = 64
    top_c, mid_c, glow_c, fg_c = [np.array(c, dtype=np.float32) for c in T3_MOODS[mood]]
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    yn = yy / (S - 1.0)
    xn = xx / (S - 1.0)

    # Sky gradient
    horizon = rng.uniform(0.54, 0.66)
    sky_t = np.clip(yn / horizon, 0.0, 1.0)[..., None]
    img = top_c * (1.0 - sky_t) + mid_c * sky_t

    # Stars / Galaxy background
    if scene == "galaxy" or accent == "stars":
        if scene == "galaxy":
            cx, cy = rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.60)
            dx, dy = xn - cx, yn - cy
            ang = math.atan2(0.5, 1.0)
            rx = dx * math.cos(ang) - dy * math.sin(ang)
            ry = (dx * math.sin(ang) + dy * math.cos(ang)) * 2.4
            band = np.exp(-(rx * rx * 4.0 + ry * ry * 14.0))
            core = np.exp(-(dx * dx + dy * dy) * 28.0)
            img = top_c * 0.45 + mid_c * band[..., None] * 0.85 + glow_c * core[..., None] * 1.1
        for _ in range(32 if scene == "galaxy" else 18):
            sx, sy = rng.randint(0, S - 1), rng.randint(0, int(S * (0.95 if scene == "galaxy" else horizon)))
            br = rng.uniform(0.7, 1.0)
            img[sy, sx] = np.clip(img[sy, sx] * 0.2 + np.array([255, 250, 240]) * br, 0, 255)

    # Aurora ribbons
    if scene == "aurora":
        phase = rng.uniform(0, 6.28)
        wave = 0.26 + 0.09 * np.sin(xn * 6.5 + phase) + 0.04 * np.cos(xn * 12.0 - phase)
        rib = np.exp(-((yn - wave) ** 2) / 0.012) * np.clip(1.2 - yn / horizon, 0.0, 1.0)
        img = img + glow_c * rib[..., None] * 0.95

    # Rainbow arc
    if accent == "rainbow":
        cx, cy = 0.5 + rng.uniform(-0.08, 0.08), horizon + 0.08
        dist = np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
        rb_cols = [(245, 70, 70), (250, 165, 50), (250, 235, 70), (70, 215, 110), (70, 165, 245), (165, 90, 245)]
        for k, rc in enumerate(rb_cols):
            r0 = 0.30 + k * 0.025
            mask = np.exp(-((dist - r0) ** 2) / 0.00022) * (yn < horizon)
            img = img * (1.0 - 0.55 * mask[..., None]) + np.array(rc, dtype=np.float32) * (0.55 * mask[..., None])

    # Sun / Moon / Ringed Planet
    cx_cel = rng.uniform(0.28, 0.72)
    cy_cel = rng.uniform(0.20, horizon - 0.14)
    if accent == "sun" or scene == "sunset":
        r = rng.uniform(0.08, 0.13)
        d = np.sqrt((xn - cx_cel) ** 2 + (yn - cy_cel) ** 2)
        halo = np.exp(-(d / (r * 2.4)) ** 2) * 0.65
        disc = np.clip((r - d) * 35.0, 0.0, 1.0)
        img = img + glow_c * halo[..., None]
        img = img * (1.0 - disc[..., None]) + np.array([255, 246, 200], dtype=np.float32) * disc[..., None]
    elif accent == "moon":
        r = rng.uniform(0.07, 0.11)
        d = np.sqrt((xn - cx_cel) ** 2 + (yn - cy_cel) ** 2)
        halo = np.exp(-(d / (r * 2.2)) ** 2) * 0.45
        disc = np.clip((r - d) * 40.0, 0.0, 1.0)
        img = img + glow_c * halo[..., None]
        img = img * (1.0 - disc[..., None]) + np.array([242, 246, 255], dtype=np.float32) * disc[..., None]
    elif accent == "planet":
        r = rng.uniform(0.11, 0.16)
        d = np.sqrt((xn - cx_cel) ** 2 + (yn - cy_cel) ** 2)
        disc = np.clip((r - d) * 35.0, 0.0, 1.0)
        shade = np.clip(0.5 + 0.5 * ((xn - cx_cel) - (yn - cy_cel)) / r, 0.25, 1.15)
        pcol = (glow_c * 0.7 + mid_c * 0.3) * shade[..., None]
        img = img * (1.0 - disc[..., None]) + pcol * disc[..., None]
        # Ring
        dx, dy = xn - cx_cel, yn - cy_cel
        rx = dx * 0.92 - dy * 0.38
        ry = (dx * 0.38 + dy * 0.92) * 3.8
        rd = np.sqrt(rx * rx + ry * ry)
        ring = np.exp(-((rd - r * 1.65) ** 2) / 0.0008) * ((disc < 0.5) | (dy > 0))
        img = img * (1.0 - 0.75 * ring[..., None]) + glow_c * (0.75 * ring[..., None])

    # Soft clouds
    if accent == "clouds":
        for _ in range(4):
            ccx, ccy = rng.uniform(0.12, 0.88), rng.uniform(0.12, horizon - 0.10)
            cw, ch = rng.uniform(0.10, 0.20), rng.uniform(0.035, 0.065)
            cl = np.exp(-(((xn - ccx) / cw) ** 2 + ((yn - ccy) / ch) ** 2))
            ccol = glow_c * 0.45 + np.array([245, 245, 252], dtype=np.float32) * 0.55
            img = img * (1.0 - 0.65 * cl[..., None]) + ccol * (0.65 * cl[..., None])

    # Scene-specific foreground
    if scene in ("ocean", "lake", "sunset"):
        h_row = int(horizon * S)
        # Water reflection of upper sky with ripple shimmer
        for row in range(h_row, S):
            ref_row = max(0, h_row - 1 - int((row - h_row) * 0.85))
            rip = 0.86 + 0.14 * math.sin(row * 1.45 + rng.uniform(-0.3, 0.3))
            img[row] = img[ref_row] * 0.72 * rip + fg_c * 0.28
        # Sun/moon shimmer path on water
        shimmer = np.exp(-((xn - cx_cel) / 0.12) ** 2) * (yn >= horizon)
        waves = 0.5 + 0.5 * np.sin(yy * 2.1 + xx * 0.3)
        img = img + glow_c * (shimmer * waves * 0.45)[..., None]

    if scene in ("mountain", "aurora", "lake", "volcano"):
        ph = rng.uniform(0, 6.28)
        if scene == "volcano":
            peak = horizon - 0.30 * np.exp(-((xn - 0.5) / 0.24) ** 2)
            # Crater lava glow
            lava = np.exp(-(((xn - 0.5) / 0.09) ** 2 + ((yn - (horizon - 0.30)) / 0.07) ** 2))
            img = img + np.array([255, 110, 30], dtype=np.float32) * lava[..., None] * 1.1
        else:
            peak = (horizon - 0.06
                    - 0.16 * np.abs(np.sin(xn * 4.2 + ph))
                    - 0.08 * np.abs(np.sin(xn * 9.5 + ph * 1.7)))
        m_mask = (yn >= peak) & (yn < (horizon if scene == "lake" else 1.05))
        img = np.where(m_mask[..., None], fg_c * 0.85 + top_c * 0.15, img)

    if scene == "desert":
        d1 = horizon - 0.02 + 0.07 * np.sin(xn * 5.0 + rng.uniform(0, 6))
        d2 = horizon + 0.14 + 0.06 * np.sin(xn * 6.5 + rng.uniform(0, 6))
        sand1 = mid_c * 0.65 + np.array([185, 128, 62], dtype=np.float32) * 0.35
        sand2 = fg_c * 0.55 + np.array([142, 82, 36], dtype=np.float32) * 0.45
        img = np.where((yn >= d1)[..., None], sand1, img)
        img = np.where((yn >= d2)[..., None], sand2, img)

    if scene == "forest":
        ground = horizon + 0.08
        img = np.where((yn >= ground)[..., None], fg_c * 0.7, img)
        for tx in range(2, S - 2, 5):
            th = rng.randint(12, 22)
            base_y = int(ground * S) + rng.randint(-2, 4)
            for ty in range(max(0, base_y - th), min(S, base_y)):
                half_w = max(1, int((ty - (base_y - th)) * 0.28))
                img[ty, max(0, tx - half_w):min(S, tx + half_w + 1)] = fg_c * 0.65

    if scene == "city":
        base_y = int((horizon + 0.08) * S)
        img[base_y:, :] = fg_c * 0.55
        x_cur = 1
        while x_cur < S - 2:
            bw = rng.randint(5, 10)
            bh = rng.randint(10, 28)
            x_end = min(S, x_cur + bw)
            y_top = max(6, base_y - bh)
            img[y_top:base_y, x_cur:x_end] = fg_c * 0.75 + np.array([12, 12, 22])
            # Lit neon windows
            for wy in range(y_top + 2, base_y - 2, 3):
                for wx in range(x_cur + 1, x_end - 1, 2):
                    if rng.random() < 0.55:
                        img[wy, wx] = glow_c
            x_cur = x_end + rng.randint(1, 2)

    return np.clip(img, 0, 255).astype(np.uint8)


def generate_tier3_dataset(num_samples: int, seed: int = 303):
    rng = random.Random(seed)
    imgs = np.zeros((num_samples, 3, 64, 64), dtype=np.float32)
    toks = np.zeros((num_samples, 16), dtype=np.int64)
    moods = list(T3_MOODS.keys())

    for i in range(num_samples):
        sc = rng.choice(T3_SCENES)
        md = rng.choice(moods)
        ac = rng.choice(T3_ACCENTS)
        arr = _render_t3_scene(sc, md, ac, rng)
        imgs[i] = (arr.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)
        prompt = f"{md} {sc} {ac}"
        toks[i] = encode_prompt(prompt, T3_VOCAB, 16)
    return imgs, toks


# =============================================================================
# 3. Training Loops (Diffusion + SpatialVAE) & DDIM Preview Sampler
# =============================================================================

def make_2d_sincos_pos_embed(gh: int, gw: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    quarter = dim // 4
    omega = np.arange(quarter, dtype=np.float32) / float(quarter)
    omega = 1.0 / (10000.0 ** omega)
    gy, gx = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    out_y = gy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = gx.reshape(-1, 1) * omega.reshape(1, -1)
    emb = np.concatenate([np.sin(out_y), np.cos(out_y), np.sin(out_x), np.cos(out_x)], axis=1)
    return torch.from_numpy(emb.astype(np.float32))


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


@torch.no_grad()
def sample_flow_preview(model: RCRETextDiT, prompts: list, vocab: dict,
                        device, steps: int = 25, guidance_scale: float = 3.5, clip_limit: float = 1.0,
                        seed: int = 42):
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = len(prompts)
    C, H, W = model.cfg["in_channels"], model.cfg["height"], model.cfg["width"]
    x = torch.randn((N, C, H, W), generator=g).to(device)
    toks = torch.tensor(np.stack([encode_prompt(p, vocab, model.cfg["max_tokens"]) for p in prompts]),
                        dtype=torch.long, device=device)
    null_toks = torch.zeros_like(toks)
    txt_c = model.encode_text(toks)
    txt_u = model.encode_text(null_toks)

    dt = 1.0 / float(steps)
    for k in range(steps):
        t_val = 1.0 - k * dt
        t_vec = torch.full((N,), t_val * 100.0, device=device)
        vu = model.forward_with_cond(x, t_vec, txt_u)
        vc = model.forward_with_cond(x, t_vec, txt_c)
        v = vu + guidance_scale * (vc - vu)
        x = x - dt * v
    return x.clamp(-clip_limit, clip_limit).cpu()


def save_grid_png(tensors: torch.Tensor, path: Path, scale: int = 4, nearest: bool = False):
    """Saves [N, 3, H, W] tensor in [-1, 1] as a clean horizontal/grid PNG."""
    N, _, H, W = tensors.shape
    cols = min(N, 4)
    rows = (N + cols - 1) // cols
    pad = 4
    sh, sw = H * scale, W * scale
    grid = Image.new("RGB", (cols * sw + (cols + 1) * pad, rows * sh + (rows + 1) * pad), (15, 20, 32))
    resamp = Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC
    for i in range(N):
        arr = ((tensors[i].clamp(-1, 1).numpy().transpose(1, 2, 0) + 1.0) * 127.5).astype(np.uint8)
        im = Image.fromarray(arr).resize((sw, sh), resamp)
        r, c = divmod(i, cols)
        grid.paste(im, (pad + c * (sw + pad), pad + r * (sh + pad)))
    grid.save(path)


def save_flat_f32(tensors: list, path: Path):
    flat = np.concatenate([t.astype(np.float32).ravel() for t in tensors])
    flat.tofile(path)
    return int(flat.size)


def train_textdit(name: str, data_x: np.ndarray, data_toks: np.ndarray, cfg: dict,
                  device, epochs: int, batch_size: int, lr: float, p_uncond: float = 0.12):
    print(f"\n=== Training {name} [Rectified Flow] ({len(data_x)} samples, {epochs} epochs, bs={batch_size}) ===")

    model = RCRETextDiT(**cfg).to(device)
    # Initialize 2D sinusoidal positional embeddings (Peebles & Xie DiT)
    model.pos_emb.data.copy_(make_2d_sincos_pos_embed(model.gh, model.gw, cfg["embed_dim"]).to(device))
    ema = copy.deepcopy(model).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {nparams:,} (~{nparams * 1.06 / 1e6:.2f} MB in Q8_0)")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * (len(data_x) // batch_size)
    warmup = min(300, max(1, total_steps // 15))

    def lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    x_tensor = torch.from_numpy(data_x)
    t_tensor = torch.from_numpy(data_toks)
    N = len(data_x)

    t0 = time.time()
    step = 0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N)
        ep_loss = 0.0
        nb = 0
        model.train()
        for start in range(0, N - batch_size + 1, batch_size):
            idx = perm[start:start + batch_size]
            x0 = x_tensor[idx].to(device)
            toks = t_tensor[idx].to(device).clone()

            # Classifier-Free Guidance conditioning dropout
            drop_mask = torch.rand(batch_size, device=device) < p_uncond
            toks[drop_mask] = 0

            # Logit-normal timestep sampling (SD3 / Flux) mixed with uniform edges
            u = torch.sigmoid(torch.randn(batch_size, device=device) * 0.85)
            uni = torch.rand(batch_size, device=device)
            use_uni = torch.rand(batch_size, device=device) < 0.25
            t = torch.where(use_uni, uni, u)

            noise = torch.randn_like(x0)
            tv4 = t.view(-1, 1, 1, 1)
            x_t = (1.0 - tv4) * x0 + tv4 * noise
            target_v = noise - x0

            pred_v = model(x_t, t * 100.0, toks)
            loss = F.mse_loss(pred_v, target_v)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema, model, decay=0.995 if step > 300 else 0.96)

            ep_loss += loss.item()
            nb += 1
            step += 1

        if ep == 1 or ep % max(1, epochs // 6) == 0 or ep == epochs:
            print(f"  Epoch {ep:3d}/{epochs} | FlowMSE={ep_loss / max(1, nb):.5f} | elapsed={time.time() - t0:.1f}s", flush=True)

    return ema.cpu()


def train_spatial_vae(data_x: np.ndarray, device, epochs: int = 25, batch_size: int = 64, lr: float = 2e-3):
    print(f"\n=== Training Tier 3 SpatialVAE ({len(data_x)} 64x64 images, {epochs} epochs) ===")
    vae = RCRESpatialVAE(in_channels=3, height=64, width=64, base_channels=32, latent_channels=4, latent_scale=1.0).to(device)
    nparams = sum(p.numel() for p in vae.parameters())
    print(f"  VAE Parameters: {nparams:,} (~{nparams * 1.06 / 1e3:.1f} KB in Q8_0)")

    opt = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=1e-5)
    total_steps = epochs * (len(data_x) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    x_tensor = torch.from_numpy(data_x)
    N = len(data_x)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        perm = torch.randperm(N)
        ep_rec, ep_kl, nb = 0.0, 0.0, 0
        vae.train()
        for start in range(0, N - batch_size + 1, batch_size):
            x = x_tensor[perm[start:start + batch_size]].to(device)
            mu, lv = vae.encode(x)
            lv = torch.clamp(lv, -10.0, 4.0)
            std = torch.exp(0.5 * lv)
            z = mu + std * torch.randn_like(std)
            rec = vae.decode(z)

            rec_loss = F.mse_loss(rec, x) + 0.25 * F.l1_loss(rec, x)
            kl_loss = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
            loss = rec_loss + 2e-4 * kl_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_rec += F.mse_loss(rec, x).item()
            ep_kl += kl_loss.item()
            nb += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            mse = ep_rec / max(1, nb)
            psnr = 10.0 * math.log10(4.0 / max(1e-8, mse))
            print(f"  Epoch {ep:3d}/{epochs} | MSE={mse:.5f} | PSNR={psnr:.2f} dB | KL={ep_kl / max(1, nb):.3f} | {time.time() - t0:.1f}s")

    # Encode full dataset to compute exact latent_scale = 1 / std(mu)
    vae.eval()
    latents = []
    with torch.no_grad():
        for start in range(0, N, 128):
            x = x_tensor[start:start + 128].to(device)
            mu, _ = vae.encode(x)
            latents.append(mu.cpu().numpy())
    latents = np.concatenate(latents, axis=0).astype(np.float32)
    z_std = float(np.std(latents))
    latent_scale = round(1.0 / max(z_std, 1e-4), 4)
    print(f"  Raw latent std={z_std:.4f} -> setting latent_scale={latent_scale:.4f}")
    vae.cfg["latent_scale"] = latent_scale
    scaled_latents = (latents * latent_scale).astype(np.float32)
    return vae.cpu(), scaled_latents


def dump_parity_vectors_dit(model: RCRETextDiT, out_dir: Path, prefix: str):
    model.eval()
    g = torch.Generator().manual_seed(777)
    x = torch.randn((1, model.cfg["in_channels"], model.cfg["height"], model.cfg["width"]), generator=g)
    ts = torch.tensor([50.0], dtype=torch.float32)
    toks = torch.zeros((1, model.cfg["max_tokens"]), dtype=torch.long)
    toks[0, 0] = 1
    toks[0, 1] = min(2, model.cfg["vocab_size"] - 1)
    with torch.no_grad():
        y = model(x, ts, toks)
    x.numpy().astype(np.float32).tofile(out_dir / f"{prefix}_parity_in.bin")
    y.numpy().astype(np.float32).tofile(out_dir / f"{prefix}_parity_out.bin")


def dump_parity_vectors_vae(vae: RCRESpatialVAE, out_dir: Path, prefix: str):
    vae.eval()
    g = torch.Generator().manual_seed(888)
    z = torch.randn((1, vae.cfg["latent_channels"], vae.cfg["height"] // 4, vae.cfg["width"] // 4), generator=g)
    with torch.no_grad():
        y = vae.decode(z)
    z.numpy().astype(np.float32).tofile(out_dir / f"{prefix}_parity_in.bin")
    y.numpy().astype(np.float32).tofile(out_dir / f"{prefix}_parity_out.bin")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--tiers", type=str, default="1,2,3")
    parser.add_argument("--fast", action="store_true", help="Shorter smoke run")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiers = {int(x.strip()) for x in args.tiers.split(",") if x.strip()}

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    torch.manual_seed(42)
    np.random.seed(42)

    manifest = {"schedule": {"num_steps": 200, "type": "rectified_flow"}, "tiers": {}}

    # ==================== TIER 1 ====================
    if 1 in tiers:
        n1 = 6000 if args.fast else 18000
        ep1 = 25 if args.fast else 75
        imgs1, toks1 = generate_tier1_dataset(n1, seed=101)
        cfg1 = dict(
            in_channels=3, height=32, width=32, patch_size=4,
            embed_dim=128, num_heads=4, num_layers=6, mlp_dim=256,
            vocab_size=len(T1_VOCAB), max_tokens=16,
        )
        m1 = train_textdit("Tier 1 (32x32 Compositional Shapes)", imgs1, toks1, cfg1,
                           device=device, epochs=ep1, batch_size=128, lr=1e-3)
        save_flat_f32(m1.export_rcre_tensors(), out_dir / "tier1_dit.f32")
        dump_parity_vectors_dit(m1, out_dir, "tier1_dit")

        t1_prompts = [
            "large gold star center on navy",
            "red circle top left and cyan square bottom right on black",
            "large pink heart center on sunset",
            "medium yellow moon top right on navy",
            "green triangle bottom left and orange diamond top right on grid",
            "large cyan ring center on forest",
            "purple hexagon center on sky",
            "white cross top left and red star bottom right on black",
        ]
        prev1 = sample_flow_preview(m1.to(device), t1_prompts, T1_VOCAB, device, steps=24, guidance_scale=3.5, clip_limit=1.0)
        save_grid_png(prev1, out_dir / "preview_tier1.png", scale=4, nearest=False)
        manifest["tiers"]["tier1"] = {
            "name": "Tier 1: Compositional Scenes (32x32 Pixel DiT)",
            "kind": "pixel_dit",
            "dit_file": "tier1_dit.rgq1",
            "dit_cfg": cfg1,
            "vocab": T1_VOCAB,
            "clip_limit": 1.0,
            "default_guidance": 3.5,
            "default_steps": 24,
            "pixelated": False,
            "examples": t1_prompts[:6],
        }

    # ==================== TIER 2 ====================
    if 2 in tiers:
        n2 = 6000 if args.fast else 16000
        ep2 = 25 if args.fast else 75
        imgs2, toks2 = generate_tier2_dataset(n2, seed=202)
        cfg2 = dict(
            in_channels=3, height=32, width=32, patch_size=4,
            embed_dim=128, num_heads=4, num_layers=6, mlp_dim=256,
            vocab_size=len(T2_VOCAB), max_tokens=12,
        )
        m2 = train_textdit("Tier 2 (32x32 Pixel-Art Sprites)", imgs2, toks2, cfg2,
                           device=device, epochs=ep2, batch_size=128, lr=1e-3)
        save_flat_f32(m2.export_rcre_tensors(), out_dir / "tier2_dit.f32")
        dump_parity_vectors_dit(m2, out_dir, "tier2_dit")

        t2_prompts = [
            "blue wizard starry",
            "red dragon glowing dark",
            "yellow crown dungeon",
            "green potion glowing dark",
            "cyan robot starry",
            "pink cat sky",
            "orange rocket starry",
            "purple castle glowing dark",
        ]
        prev2 = sample_flow_preview(m2.to(device), t2_prompts, T2_VOCAB, device, steps=24, guidance_scale=4.0, clip_limit=1.0)
        save_grid_png(prev2, out_dir / "preview_tier2.png", scale=4, nearest=True)
        manifest["tiers"]["tier2"] = {
            "name": "Tier 2: Pixel-Art Sprites (32x32 Pixel DiT)",
            "kind": "pixel_dit",
            "dit_file": "tier2_dit.rgq1",
            "dit_cfg": cfg2,
            "vocab": T2_VOCAB,
            "clip_limit": 1.0,
            "default_guidance": 4.0,
            "default_steps": 24,
            "pixelated": True,
            "examples": t2_prompts[:6],
        }

    # ==================== TIER 3 ====================
    if 3 in tiers:
        n3 = 5000 if args.fast else 14000
        ep_vae = 15 if args.fast else 30
        ep_dit = 25 if args.fast else 80
        imgs3, toks3 = generate_tier3_dataset(n3, seed=303)
        vae3, latents3 = train_spatial_vae(imgs3, device=device, epochs=ep_vae, batch_size=64, lr=2e-3)
        save_flat_f32(vae3.export_rcre_tensors(), out_dir / "tier3_vae.f32")
        dump_parity_vectors_vae(vae3, out_dir, "tier3_vae")

        cfg3 = dict(
            in_channels=4, height=16, width=16, patch_size=2,
            embed_dim=128, num_heads=4, num_layers=6, mlp_dim=256,
            vocab_size=len(T3_VOCAB), max_tokens=16,
        )
        m3 = train_textdit("Tier 3 (64x64 Latent Diffusion DiT)", latents3, toks3, cfg3,
                           device=device, epochs=ep_dit, batch_size=128, lr=1e-3)
        save_flat_f32(m3.export_rcre_tensors(), out_dir / "tier3_dit.f32")
        dump_parity_vectors_dit(m3, out_dir, "tier3_dit")

        t3_prompts = [
            "golden sunset ocean sun",
            "emerald aurora mountain stars",
            "violet galaxy planet",
            "neon city moon",
            "crimson volcano clouds",
            "pastel lake rainbow",
            "cyan ocean clouds",
            "midnight forest moon",
        ]
        lat_prev = sample_flow_preview(m3.to(device), t3_prompts, T3_VOCAB, device, steps=24, guidance_scale=3.5, clip_limit=3.5)
        vae3 = vae3.to(device).eval()
        with torch.no_grad():
            rgb_prev = vae3.decode(lat_prev.to(device)).cpu()
        save_grid_png(rgb_prev, out_dir / "preview_tier3.png", scale=2, nearest=False)
        manifest["tiers"]["tier3"] = {
            "name": "Tier 3: 64x64 Latent Diffusion (DiT + SpatialVAE)",
            "kind": "latent_dit",
            "dit_file": "tier3_dit.rgq1",
            "vae_file": "tier3_vae.rgq1",
            "dit_cfg": cfg3,
            "vae_cfg": vae3.cfg,
            "vocab": T3_VOCAB,
            "clip_limit": 3.5,
            "default_guidance": 3.5,
            "default_steps": 24,
            "pixelated": False,
            "examples": t3_prompts[:6],
        }

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n✅ Saved all artifacts to {out_dir}")


if __name__ == "__main__":
    main()

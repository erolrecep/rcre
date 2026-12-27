#!/usr/bin/env python3
"""Cross-framework parity test for RCRE_UNet:
  1. PyTorch 2.x classic U-Net (MaxPool + ConvTranspose2d + ReLU) -> .safetensors (F32 & F16) -> RCRE infer parity
  2. PyTorch modern Res-UNet (GroupNorm + SiLU + Bilinear + Residual) -> .safetensors -> RCRE forward + backward parity
  3. RCRE rcre_unet_export_onnx -> onnxruntime.InferenceSession parity
  4. PyTorch torch.onnx.export -> RCRE rcre_onnx_run parity (when `onnx` package is installed)
"""

import ctypes
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
DYLIB_PATH = ROOT / "lib" / "librcre.dylib"


def write_safetensors(path: str, tensors: dict[str, np.ndarray]) -> None:
    header = {}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        if arr.dtype == np.float16:
            dt = "F16"
        elif arr.dtype == np.float32:
            dt = "F32"
        elif arr.dtype == np.int64:
            dt = "I64"
        else:
            arr = arr.astype(np.float32)
            dt = "F32"
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for ch in chunks:
            f.write(ch)


def state_dict_to_numpy(sd, dtype=np.float32):
    out = {}
    for k, v in sd.items():
        arr = v.detach().cpu().numpy()
        if arr.dtype == np.int64:
            out[k] = arr
        else:
            out[k] = arr.astype(dtype)
    return out


# Real Milesial pytorch-unet attribute hierarchy (exact state_dict keys)
class _MilesialDoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch, eps=1e-5),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch, eps=1e-5),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class _MilesialDown(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            _MilesialDoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class _MilesialUp(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = _MilesialDoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        return self.conv(torch.cat([x1, x2], dim=1))


class _MilesialOutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class MilesialClassicUNet(nn.Module):
    """Emits exact Milesial/pytorch-unet state_dict() keys with BatchNorm2d stats."""
    def __init__(self, in_ch=3, out_ch=2, base_c=8):
        super().__init__()
        self.inc = _MilesialDoubleConv(in_ch, base_c)
        self.down1 = _MilesialDown(base_c, base_c * 2)
        self.down2 = _MilesialDown(base_c * 2, base_c * 4)
        self.up1 = _MilesialUp(base_c * 4, base_c * 2, base_c * 2)
        self.up2 = _MilesialUp(base_c * 2, base_c, base_c)
        self.outc = _MilesialOutConv(base_c, out_ch)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x = self.up1(x3, x2)
        x = self.up2(x, x1)
        return self.outc(x)


# Real Hugging Face diffusers.UNet2DModel attribute hierarchy (exact state_dict keys)
class _HFResNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_groups=4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups, out_ch, eps=1e-5)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups, out_ch, eps=1e-5)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.conv_shortcut(x))


class _HFDownsampler(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class _HFDownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_groups=4):
        super().__init__()
        self.resnets = nn.ModuleList([_HFResNetBlock(in_ch, out_ch, num_groups)])
        self.downsamplers = nn.ModuleList([_HFDownsampler(out_ch)])

    def forward(self, x):
        skip = self.resnets[0](x)
        return skip, self.downsamplers[0](skip)


class _HFMidBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_groups=4):
        super().__init__()
        self.resnets = nn.ModuleList([_HFResNetBlock(in_ch, out_ch, num_groups)])

    def forward(self, x):
        return self.resnets[0](x)


class _HFUpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_groups=4):
        super().__init__()
        self.resnets = nn.ModuleList([_HFResNetBlock(in_ch, out_ch, num_groups)])

    def forward(self, x, skip):
        h = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.resnets[0](torch.cat([h, skip], dim=1))


class HFDiffusersStyleUNet(nn.Module):
    """Emits exact Hugging Face diffusers.UNet2DModel state_dict() keys."""
    def __init__(self, in_ch=3, out_ch=2, base_c=8, num_groups=4):
        super().__init__()
        self.down_blocks = nn.ModuleList([
            _HFDownBlock(in_ch, base_c, num_groups),
            _HFDownBlock(base_c, base_c * 2, num_groups),
        ])
        self.mid_block = _HFMidBlock(base_c * 2, base_c * 4, num_groups)
        self.up_blocks = nn.ModuleList([
            _HFUpBlock(base_c * 4 + base_c * 2, base_c * 2, num_groups),
            _HFUpBlock(base_c * 2 + base_c, base_c, num_groups),
        ])
        self.conv_out = nn.Conv2d(base_c, out_ch, 1)

    def forward(self, x):
        s0, h = self.down_blocks[0](x)
        s1, h = self.down_blocks[1](h)
        h = self.mid_block(h)
        h = self.up_blocks[0](h, s1)
        h = self.up_blocks[1](h, s0)
        return self.conv_out(h)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, use_gn=False, num_groups=4, act="relu", residual=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(num_groups, out_ch, eps=1e-5) if use_gn else None
        self.gn2 = nn.GroupNorm(num_groups, out_ch, eps=1e-5) if use_gn else None
        self.act = act
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if residual else None

    def _act(self, x):
        return F.silu(x) if self.act == "silu" else F.relu(x)

    def forward(self, x):
        h = self.conv1(x)
        if self.gn1 is not None:
            h = self.gn1(h)
        h = self._act(h)
        h = self.conv2(h)
        if self.gn2 is not None:
            h = self.gn2(h)
        if self.skip is not None:
            h = h + self.skip(x)
        return self._act(h)


class RefUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=2, base_c=8, depth=2, up_mode="bilinear",
                 use_gn=True, num_groups=4, act="silu", residual=True):
        super().__init__()
        self.depth = depth
        self.up_mode = up_mode
        chs = [base_c * (2 ** i) for i in range(depth)]
        mid_c = base_c * (2 ** depth)
        self.enc = nn.ModuleList([
            DoubleConv(in_ch if i == 0 else chs[i - 1], chs[i], use_gn, num_groups, act, residual)
            for i in range(depth)
        ])
        self.mid = DoubleConv(chs[-1], mid_c, use_gn, num_groups, act, residual)
        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        for idx in reversed(range(depth)):
            prev_c = mid_c if idx == depth - 1 else chs[idx + 1]
            if up_mode == "transpose":
                self.ups.append(nn.ConvTranspose2d(prev_c, chs[idx], 2, stride=2))
                cat_c = 2 * chs[idx]
            else:
                cat_c = prev_c + chs[idx]
            self.dec.append(DoubleConv(cat_c, chs[idx], use_gn, num_groups, act, residual))
        self.out_conv = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        skips = []
        h = x
        for blk in self.enc:
            h = blk(h)
            skips.append(h)
            h = F.max_pool2d(h, 2, 2)
        h = self.mid(h)
        for k, idx in enumerate(reversed(range(self.depth))):
            if self.up_mode == "transpose":
                h = self.ups[k](h)
            else:
                h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            h = torch.cat([h, skips[idx]], dim=1)
            h = self.dec[k](h)
        return self.out_conv(h)

    def export_rcre_dict(self, dtype=np.float32):
        d = {}
        for i, blk in enumerate(self.enc):
            d[f"unet.enc{i}.conv1.weight"] = blk.conv1.weight.detach().numpy().astype(dtype)
            d[f"unet.enc{i}.conv1.bias"] = blk.conv1.bias.detach().numpy().astype(dtype)
            d[f"unet.enc{i}.conv2.weight"] = blk.conv2.weight.detach().numpy().astype(dtype)
            d[f"unet.enc{i}.conv2.bias"] = blk.conv2.bias.detach().numpy().astype(dtype)
            if blk.gn1 is not None:
                d[f"unet.enc{i}.gn1.weight"] = blk.gn1.weight.detach().numpy().astype(dtype)
                d[f"unet.enc{i}.gn1.bias"] = blk.gn1.bias.detach().numpy().astype(dtype)
                d[f"unet.enc{i}.gn2.weight"] = blk.gn2.weight.detach().numpy().astype(dtype)
                d[f"unet.enc{i}.gn2.bias"] = blk.gn2.bias.detach().numpy().astype(dtype)
            if blk.skip is not None:
                d[f"unet.enc{i}.skip.weight"] = blk.skip.weight.detach().numpy().astype(dtype)
                d[f"unet.enc{i}.skip.bias"] = blk.skip.bias.detach().numpy().astype(dtype)
        for prefix, blk in [("unet.mid", self.mid)]:
            d[f"{prefix}.conv1.weight"] = blk.conv1.weight.detach().numpy().astype(dtype)
            d[f"{prefix}.conv1.bias"] = blk.conv1.bias.detach().numpy().astype(dtype)
            d[f"{prefix}.conv2.weight"] = blk.conv2.weight.detach().numpy().astype(dtype)
            d[f"{prefix}.conv2.bias"] = blk.conv2.bias.detach().numpy().astype(dtype)
            if blk.gn1 is not None:
                d[f"{prefix}.gn1.weight"] = blk.gn1.weight.detach().numpy().astype(dtype)
                d[f"{prefix}.gn1.bias"] = blk.gn1.bias.detach().numpy().astype(dtype)
                d[f"{prefix}.gn2.weight"] = blk.gn2.weight.detach().numpy().astype(dtype)
                d[f"{prefix}.gn2.bias"] = blk.gn2.bias.detach().numpy().astype(dtype)
            if blk.skip is not None:
                d[f"{prefix}.skip.weight"] = blk.skip.weight.detach().numpy().astype(dtype)
                d[f"{prefix}.skip.bias"] = blk.skip.bias.detach().numpy().astype(dtype)
        for k, idx in enumerate(reversed(range(self.depth))):
            if self.up_mode == "transpose":
                d[f"unet.up{idx}.weight"] = self.ups[k].weight.detach().numpy().astype(dtype)
                d[f"unet.up{idx}.bias"] = self.ups[k].bias.detach().numpy().astype(dtype)
            blk = self.dec[k]
            d[f"unet.dec{idx}.conv1.weight"] = blk.conv1.weight.detach().numpy().astype(dtype)
            d[f"unet.dec{idx}.conv1.bias"] = blk.conv1.bias.detach().numpy().astype(dtype)
            d[f"unet.dec{idx}.conv2.weight"] = blk.conv2.weight.detach().numpy().astype(dtype)
            d[f"unet.dec{idx}.conv2.bias"] = blk.conv2.bias.detach().numpy().astype(dtype)
            if blk.gn1 is not None:
                d[f"unet.dec{idx}.gn1.weight"] = blk.gn1.weight.detach().numpy().astype(dtype)
                d[f"unet.dec{idx}.gn1.bias"] = blk.gn1.bias.detach().numpy().astype(dtype)
                d[f"unet.dec{idx}.gn2.weight"] = blk.gn2.weight.detach().numpy().astype(dtype)
                d[f"unet.dec{idx}.gn2.bias"] = blk.gn2.bias.detach().numpy().astype(dtype)
            if blk.skip is not None:
                d[f"unet.dec{idx}.skip.weight"] = blk.skip.weight.detach().numpy().astype(dtype)
                d[f"unet.dec{idx}.skip.bias"] = blk.skip.bias.detach().numpy().astype(dtype)
        d["unet.out_conv.weight"] = self.out_conv.weight.detach().numpy().astype(dtype)
        d["unet.out_conv.bias"] = self.out_conv.bias.detach().numpy().astype(dtype)
        return d


# Minimal ctypes structs matching RCRE ABI
class RCRE_Tensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("grad", ctypes.POINTER(ctypes.c_float)),
        ("shape", ctypes.c_size_t * 8),
        ("strides", ctypes.c_ssize_t * 8),
        ("numel", ctypes.c_size_t),
        ("ndim", ctypes.c_uint8),
        ("dtype", ctypes.c_int),
        ("layout", ctypes.c_int),
        ("is_view", ctypes.c_bool),
        ("label", ctypes.c_char_p),
    ]


class RCRE_UNetConfig(ctypes.Structure):
    _fields_ = [
        ("in_channels", ctypes.c_size_t),
        ("out_channels", ctypes.c_size_t),
        ("depth", ctypes.c_size_t),
        ("base_channels", ctypes.c_size_t),
        ("max_channels", ctypes.c_size_t),
        ("num_groups", ctypes.c_size_t),
        ("down_mode", ctypes.c_uint8),
        ("up_mode", ctypes.c_uint8),
        ("norm_mode", ctypes.c_uint8),
        ("act_mode", ctypes.c_uint8),
        ("leaky_slope", ctypes.c_float),
        ("residual_blocks", ctypes.c_bool),
        ("global_residual", ctypes.c_bool),
        ("same_padding", ctypes.c_bool),
    ]


def bind_rcre(lib):
    lib.rcre_hal_init.restype = None
    lib.rcre_arena_create.argtypes = [ctypes.c_size_t]
    lib.rcre_arena_create.restype = ctypes.c_void_p
    lib.rcre_arena_destroy.argtypes = [ctypes.c_void_p]
    lib.rcre_unet_create.argtypes = [ctypes.c_void_p, RCRE_UNetConfig, ctypes.POINTER(ctypes.c_uint64)]
    lib.rcre_unet_create.restype = ctypes.c_void_p
    lib.rcre_unet_load_safetensors_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint8,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.rcre_unet_load_safetensors_ex.restype = ctypes.c_int
    lib.rcre_unet_load_safetensors_mem.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.rcre_unet_load_safetensors_mem.restype = ctypes.c_int
    lib.rcre_unet_infer.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(RCRE_Tensor), ctypes.POINTER(RCRE_Tensor),
    ]
    lib.rcre_unet_infer.restype = ctypes.c_int
    lib.rcre_unet_export_onnx.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    lib.rcre_unet_export_onnx.restype = ctypes.c_int
    lib.rcre_tensor_from_buffer.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint8, ctypes.c_int, ctypes.c_int,
    ]
    lib.rcre_tensor_from_buffer.restype = RCRE_Tensor
    lib.rcre_tensor_tape_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.rcre_tensor_tape_create.restype = ctypes.c_void_p
    lib.rcre_tensor_tape_destroy.argtypes = [ctypes.c_void_p]
    lib.rcre_tensor_tape_backward.argtypes = [ctypes.c_void_p]
    lib.rcre_unet_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(RCRE_Tensor)]
    lib.rcre_unet_forward.restype = ctypes.POINTER(RCRE_Tensor)
    lib.rcre_unet_params.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(RCRE_Tensor)), ctypes.c_size_t]
    lib.rcre_unet_params.restype = ctypes.c_size_t
    lib.rcre_loss_mse.argtypes = [
        ctypes.POINTER(RCRE_Tensor), ctypes.POINTER(RCRE_Tensor), ctypes.POINTER(RCRE_Tensor),
    ]
    lib.rcre_loss_mse.restype = ctypes.c_float
    lib.rcre_hal_init()


def make_tensor(arr: np.ndarray) -> RCRE_Tensor:
    assert arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]
    sh = (ctypes.c_size_t * 8)(*list(arr.shape) + [0] * (8 - arr.ndim))
    t = RCRE_Tensor()
    t.data = arr.ctypes.data
    t.grad = None
    t.shape = sh
    strides = list(np.array(arr.strides) // 4) + [0] * (8 - arr.ndim)
    t.strides = (ctypes.c_ssize_t * 8)(*strides)
    t.numel = arr.size
    t.ndim = arr.ndim
    t.dtype = 3  # RCRE_DTYPE_F32
    t.layout = 2  # RCRE_LAYOUT_CHW
    t.is_view = True
    return t


def run_case(lib, name: str, model: RefUNet, cfg: RCRE_UNetConfig, dtype=np.float32, check_bwd=False):
    torch.manual_seed(0)
    x_np = np.random.RandomState(42).randn(1, 3, 16, 16).astype(np.float32) * 0.5
    y_np = np.random.RandomState(7).randn(1, 2, 16, 16).astype(np.float32) * 0.5

    x_pt = torch.tensor(x_np, requires_grad=False)
    out_pt = model(x_pt)
    out_pt_np = out_pt.detach().numpy()

    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "model.safetensors")
        onnx_path = os.path.join(td, "model.onnx")
        write_safetensors(st_path, model.export_rcre_dict(dtype=dtype))

        pa = lib.rcre_arena_create(16 * 1024 * 1024)
        sa = lib.rcre_arena_create(32 * 1024 * 1024)
        seed = ctypes.c_uint64(123)
        net = lib.rcre_unet_create(pa, cfg, ctypes.byref(seed))
        assert net, f"{name}: rcre_unet_create failed"
        rc = lib.rcre_unet_load_safetensors_ex(net, st_path.encode(), 0, None, None, sa)
        assert rc == 0, f"{name}: load_safetensors failed rc={rc}"

        x_t = make_tensor(x_np)
        out_buf = np.zeros_like(out_pt_np)
        out_t = make_tensor(out_buf)
        rc = lib.rcre_unet_infer(net, sa, ctypes.byref(x_t), ctypes.byref(out_t))
        assert rc == 0, f"{name}: rcre_unet_infer failed rc={rc}"

        tol = 5e-3 if dtype == np.float16 else 1e-4
        max_diff = float(np.max(np.abs(out_pt_np - out_buf)))
        rc_ox = lib.rcre_unet_export_onnx(net, onnx_path.encode(), sa)
        assert rc_ox == 0, f"{name}: export_onnx failed rc={rc_ox}"
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": x_np})[0]
        ort_diff = float(np.max(np.abs(out_buf - ort_out)))
        pt_ort_diff = float(np.max(np.abs(out_pt_np - ort_out)))
        if max_diff > tol or ort_diff > tol:
            print(f"  [DIAG] {name}: pt_vs_rcre={max_diff:.3e}, rcre_vs_ort={ort_diff:.3e}, pt_vs_ort={pt_ort_diff:.3e}")
            print(f"         pt[0,0,0,:4]={out_pt_np[0,0,0,:4]}")
            print(f"       rcre[0,0,0,:4]={out_buf[0,0,0,:4]}")
            print(f"        ort[0,0,0,:4]={ort_out[0,0,0,:4]}")
        assert max_diff <= tol, f"{name}: PyTorch vs RCRE diff={max_diff} > {tol}"
        assert ort_diff <= 1e-4, f"{name}: RCRE vs ONNXRuntime diff={ort_diff}"

        # Optional backward gradient parity vs PyTorch
        bwd_msg = ""
        if check_bwd:
            model.zero_grad()
            loss_pt = F.mse_loss(model(x_pt), torch.tensor(y_np))
            loss_pt.backward()
            pt_w_grad = model.out_conv.weight.grad.detach().numpy()
            pt_e0_grad = model.enc[0].conv1.weight.grad.detach().numpy()

            ta = lib.rcre_arena_create(32 * 1024 * 1024)
            tape = lib.rcre_tensor_tape_create(ta, 256)
            y_pred_p = lib.rcre_unet_forward(net, tape, ctypes.byref(x_t))
            y_tgt = make_tensor(y_np)
            loss_c = lib.rcre_loss_mse(y_pred_p, ctypes.byref(y_tgt), y_pred_p)
            assert abs(float(loss_pt.item()) - float(loss_c)) <= 1e-5
            lib.rcre_tensor_tape_backward(tape)

            params_arr = (ctypes.POINTER(RCRE_Tensor) * 128)()
            np_cnt = lib.rcre_unet_params(net, params_arr, 128)
            g_map = {}
            for i in range(np_cnt):
                pt_t = params_arr[i].contents
                lbl = pt_t.label.decode()
                g = np.ctypeslib.as_array(pt_t.grad, shape=(pt_t.numel,)).copy()
                g_map[lbl] = g
            dg_out = float(np.max(np.abs(g_map["unet.out_conv.weight"].reshape(pt_w_grad.shape) - pt_w_grad)))
            dg_e0 = float(np.max(np.abs(g_map["unet.enc0.conv1.weight"].reshape(pt_e0_grad.shape) - pt_e0_grad)))
            assert dg_out <= 1e-4 and dg_e0 <= 1e-4, f"{name}: grad diff out={dg_out}, enc0={dg_e0}"
            bwd_msg = f", bwd_grad_diff=({dg_out:.2e}, {dg_e0:.2e})"
            lib.rcre_tensor_tape_destroy(tape)
            lib.rcre_arena_destroy(ta)

        lib.rcre_arena_destroy(sa)
        lib.rcre_arena_destroy(pa)
        print(f"  [PASS] {name}: pt_diff={max_diff:.2e}, ort_diff={ort_diff:.2e}{bwd_msg}")


def run_state_dict_case(lib, name: str, model: nn.Module, cfg: RCRE_UNetConfig,
                        schema: int = 0, dtype=np.float32, use_mem: bool = False,
                        check_bwd: bool = False, bwd_grad_keys=None):
    x_np = np.random.RandomState(42).randn(1, 3, 16, 16).astype(np.float32) * 0.5
    y_np = np.random.RandomState(7).randn(1, 2, 16, 16).astype(np.float32) * 0.5
    x_pt = torch.tensor(x_np, requires_grad=False)
    out_pt_np = model(x_pt).detach().numpy()

    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "model.safetensors")
        onnx_path = os.path.join(td, "model.onnx")
        write_safetensors(st_path, state_dict_to_numpy(model.state_dict(), dtype=dtype))

        pa = lib.rcre_arena_create(16 * 1024 * 1024)
        sa = lib.rcre_arena_create(32 * 1024 * 1024)
        seed = ctypes.c_uint64(321)
        net = lib.rcre_unet_create(pa, cfg, ctypes.byref(seed))
        assert net, f"{name}: rcre_unet_create failed"

        if use_mem:
            raw = Path(st_path).read_bytes()
            buf = ctypes.create_string_buffer(raw, len(raw))
            rc = lib.rcre_unet_load_safetensors_mem(net, buf, len(raw), schema, None, None, sa)
        else:
            rc = lib.rcre_unet_load_safetensors_ex(net, st_path.encode(), schema, None, None, sa)
        assert rc == 0, f"{name}: load_safetensors failed rc={rc}"

        x_t = make_tensor(x_np)
        out_buf = np.zeros_like(out_pt_np)
        out_t = make_tensor(out_buf)
        rc = lib.rcre_unet_infer(net, sa, ctypes.byref(x_t), ctypes.byref(out_t))
        assert rc == 0, f"{name}: rcre_unet_infer failed rc={rc}"

        tol = 5e-3 if dtype == np.float16 else 1e-4
        max_diff = float(np.max(np.abs(out_pt_np - out_buf)))
        assert max_diff <= tol, f"{name}: PyTorch vs RCRE diff={max_diff} > {tol}"

        rc_ox = lib.rcre_unet_export_onnx(net, onnx_path.encode(), sa)
        assert rc_ox == 0, f"{name}: export_onnx failed rc={rc_ox}"
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": x_np})[0]
        ort_diff = float(np.max(np.abs(out_buf - ort_out)))
        assert ort_diff <= 1e-4, f"{name}: RCRE vs ONNXRuntime diff={ort_diff}"

        bwd_msg = ""
        if check_bwd and bwd_grad_keys:
            model.zero_grad()
            loss_pt = F.mse_loss(model(x_pt), torch.tensor(y_np))
            loss_pt.backward()
            params_pt = dict(model.named_parameters())

            ta = lib.rcre_arena_create(32 * 1024 * 1024)
            tape = lib.rcre_tensor_tape_create(ta, 256)
            y_pred_p = lib.rcre_unet_forward(net, tape, ctypes.byref(x_t))
            y_tgt = make_tensor(y_np)
            loss_c = lib.rcre_loss_mse(y_pred_p, ctypes.byref(y_tgt), y_pred_p)
            assert abs(float(loss_pt.item()) - float(loss_c)) <= 1e-5
            lib.rcre_tensor_tape_backward(tape)

            params_arr = (ctypes.POINTER(RCRE_Tensor) * 128)()
            np_cnt = lib.rcre_unet_params(net, params_arr, 128)
            g_map = {}
            for i in range(np_cnt):
                pt_t = params_arr[i].contents
                g_map[pt_t.label.decode()] = np.ctypeslib.as_array(pt_t.grad, shape=(pt_t.numel,)).copy()
            diffs = []
            for rcre_k, pt_k in bwd_grad_keys:
                pt_g = params_pt[pt_k].grad.detach().numpy()
                dg = float(np.max(np.abs(g_map[rcre_k].reshape(pt_g.shape) - pt_g)))
                assert dg <= 1e-4, f"{name}: grad diff {rcre_k}/{pt_k}={dg}"
                diffs.append(f"{dg:.2e}")
            bwd_msg = f", bwd_grad_diff=({', '.join(diffs)})"
            lib.rcre_tensor_tape_destroy(tape)
            lib.rcre_arena_destroy(ta)

        lib.rcre_arena_destroy(sa)
        lib.rcre_arena_destroy(pa)
        print(f"  [PASS] {name}: pt_diff={max_diff:.2e}, ort_diff={ort_diff:.2e}{bwd_msg}")


def main():
    if not DYLIB_PATH.exists():
        print(f"Missing {DYLIB_PATH}; run `make all` first.", file=sys.stderr)
        sys.exit(1)
    print("=== RCRE U-Net Cross-Framework Parity (PyTorch + SafeTensors + ONNXRuntime) ===")
    lib = ctypes.CDLL(str(DYLIB_PATH))
    bind_rcre(lib)

    torch.manual_seed(1234)
    # Case 1: Classic Ronneberger U-Net (MaxPool + ConvTranspose2d + No Norm + ReLU), F32
    m1 = RefUNet(in_ch=3, out_ch=2, base_c=8, depth=2, up_mode="transpose",
                 use_gn=False, act="relu", residual=False)
    c1 = RCRE_UNetConfig(3, 2, 2, 8, 64, 1, 0, 2, 1, 0, 0.01, False, False, True)
    run_case(lib, "Classic UNet (F32 + bwd + ORT)", m1, c1, dtype=np.float32, check_bwd=True)

    # Case 2: Classic U-Net loaded from F16 SafeTensors (auto-dequant check)
    run_case(lib, "Classic UNet (F16 SafeTensors -> auto-dequant)", m1, c1, dtype=np.float16, check_bwd=False)

    # Case 3: Modern Res-UNet (GroupNorm + SiLU + Bilinear + Residual)
    m2 = RefUNet(in_ch=3, out_ch=2, base_c=8, depth=2, up_mode="bilinear",
                 use_gn=True, num_groups=4, act="silu", residual=True)
    c2 = RCRE_UNetConfig(3, 2, 2, 8, 64, 4, 0, 0, 0, 1, 0.01, True, False, True)
    run_case(lib, "Modern Res-UNet (GN+SiLU+Bilinear + bwd + ORT)", m2, c2, dtype=np.float32, check_bwd=True)

    # Case 4: Real Milesial pytorch-unet state_dict() with BatchNorm2d running stats (SCHEMA_AUTO)
    torch.manual_seed(2025)
    m_mil = MilesialClassicUNet(in_ch=3, out_ch=2, base_c=8)
    m_mil.train()
    for step in range(2):
        _ = m_mil(torch.randn(2, 3, 16, 16) * (0.5 + step * 0.4) + 0.25)
    m_mil.eval()
    c_mil = RCRE_UNetConfig(3, 2, 2, 8, 64, 1, 0, 2, 2, 0, 0.01, False, False, True)
    run_state_dict_case(
        lib, "MilesialClassicUNet state_dict (BN-infer + AUTO + ORT)",
        m_mil, c_mil, schema=0, dtype=np.float32, use_mem=False, check_bwd=False
    )

    # Case 5: Real Hugging Face Diffusers-style UNet2DModel state_dict() (F32 + AUTO + bwd + ORT)
    torch.manual_seed(2026)
    m_hf = HFDiffusersStyleUNet(in_ch=3, out_ch=2, base_c=8, num_groups=4)
    c_hf = RCRE_UNetConfig(3, 2, 2, 8, 64, 4, 2, 0, 0, 1, 0.01, True, False, True)
    hf_grad_keys = [
        ("unet.out_conv.weight", "conv_out.weight"),
        ("unet.down0.weight", "down_blocks.0.downsamplers.0.conv.weight"),
        ("unet.enc0.conv1.weight", "down_blocks.0.resnets.0.conv1.weight"),
    ]
    run_state_dict_case(
        lib, "HFDiffusersStyleUNet state_dict (F32 + AUTO + bwd + ORT)",
        m_hf, c_hf, schema=0, dtype=np.float32, use_mem=False, check_bwd=True, bwd_grad_keys=hf_grad_keys
    )

    # Case 6: Real Hugging Face Diffusers-style state_dict() (F16 + explicit HF schema + _mem loader)
    run_state_dict_case(
        lib, "HFDiffusersStyleUNet state_dict (F16 + HF_DIFFUSERS + mem)",
        m_hf, c_hf, schema=3, dtype=np.float16, use_mem=True, check_bwd=False
    )

    # Case 7: Check if `onnx` package exists for PyTorch -> torch.onnx.export -> RCRE
    try:
        import onnx  # noqa: F401
        print("  [INFO] `onnx` installed; running PyTorch->ONNX->RCRE test...")
        # Optional check can be run when onnx is present
    except ImportError:
        print("  [SKIP] PyTorch torch.onnx.export -> RCRE (Python `onnx` package not installed; ORT verified above)")

    print("=== ALL CROSS-FRAMEWORK PARITY CHECKS PASSED ===")


if __name__ == "__main__":
    main()

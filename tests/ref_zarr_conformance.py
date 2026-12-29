#!/usr/bin/env python3
"""Zarr v3 cross-tooling conformance — RCRE (C) <-> zarr-python.

Uses pure Python stdlib (struct, math, json) for deterministic data generation,
byte encoding, and metadata validation without direct array-library imports.
"""
import json
import math
import os
import struct
import sys

import zarr

# FNV-1a 64 (identical to the C driver)
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
M64 = (1 << 64) - 1

# 53-bit integer LCG stream (identical to the C driver)
LCG_MULT = 6364136223846793005
LCG_INC = 1442695040888963407
M53 = (1 << 53) - 1

DTYPE_ORDER = [
    "float64", "float32", "float16",
    "int64", "int32", "int16", "int8",
    "uint64", "uint32", "uint16", "uint8",
    "bool",
]

DTYPE_STRUCT = {
    "float64": "<d",
    "float32": "<f",
    "float16": "<e",
    "int64":   "<q",
    "int32":   "<i",
    "int16":   "<h",
    "int8":    "<b",
    "uint64":  "<Q",
    "uint32":  "<I",
    "uint16":  "<H",
    "uint8":   "<B",
    "bool":    "<?",
}


def fnv1a64(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & M64
    return h


def lcg_stream(seed: int, n: int) -> list[int]:
    st = seed
    out = []
    for _ in range(n):
        st = (st * LCG_MULT + LCG_INC) & M64
        out.append((st >> 11) & M53)
    return out


def prod(shape: tuple[int, ...]) -> int:
    p = 1
    for d in shape:
        p *= d
    return p


def nest_values(vals: list, shape: tuple[int, ...]):
    if len(shape) == 1:
        return vals
    stride = prod(shape[1:])
    return [nest_values(vals[i * stride:(i + 1) * stride], shape[1:]) for i in range(shape[0])]


class Spec:
    def __init__(self, name, shape, chunk, dtype, fill, zstd_level, seed):
        self.name = name
        self.shape = tuple(shape)
        self.chunk = tuple(chunk)
        self.dtype = dtype
        self.fill = fill
        self.zstd = zstd_level
        self.seed = seed
        self.ndim = len(shape)
        self.nelems = prod(shape)

    @property
    def dti(self) -> int:
        return DTYPE_ORDER.index(self.dtype)

    @property
    def is_float(self) -> bool:
        return self.dtype.startswith("float")

    def flat_values(self) -> list:
        raw = lcg_stream(self.seed, self.nelems)
        dt = self.dtype
        if dt == "float64":
            return [float(x) for x in raw]
        if dt == "float32":
            return [struct.unpack("<f", struct.pack("<f", float(x & 0xFFFFFFFFF)))[0] for x in raw]
        if dt == "float16":
            return [struct.unpack("<e", struct.pack("<e", float(x & 0x3FF)))[0] for x in raw]
        if dt == "int64":
            return [x if x < (1 << 63) else x - (1 << 64) for x in raw]
        if dt == "int32":
            return [((x & 0xFFFFFFFF) - 0x100000000) if (x & 0x80000000) else (x & 0xFFFFFFFF) for x in raw]
        if dt == "int16":
            return [((x & 0xFFFF) - 0x10000) if (x & 0x8000) else (x & 0xFFFF) for x in raw]
        if dt == "int8":
            return [((x & 0xFF) - 0x100) if (x & 0x80) else (x & 0xFF) for x in raw]
        if dt == "uint64":
            return raw
        if dt == "uint32":
            return [x & 0xFFFFFFFF for x in raw]
        if dt == "uint16":
            return [x & 0xFFFF for x in raw]
        if dt == "uint8":
            return [x & 0xFF for x in raw]
        if dt == "bool":
            return [bool(x & 1) for x in raw]
        raise ValueError(dt)

    def raw_bytes(self) -> bytes:
        fmt = DTYPE_STRUCT[self.dtype]
        vals = self.flat_values()
        return b"".join(struct.pack(fmt, v) for v in vals)

    def fill64bits(self) -> int:
        if self.is_float:
            return struct.unpack("<Q", struct.pack("<d", float(self.fill)))[0]
        return 0

    def fillint(self) -> int:
        if self.dtype == "bool":
            return 1 if self.fill else 0
        if not self.is_float:
            return int(self.fill)
        return 0


def specs():
    return [
        Spec("f8_identity",   (16, 16),      (8, 8),       "float64", 0.0,          0, 0xC0FFEE00),
        Spec("f4_identity",   (12, 20),      (4, 5),       "float32", 0.5,          0, 0xC0FFEE01),
        Spec("i8_identity",   (1000,),       (7,),         "int8",    -3,           0, 0xC0FFEE02),
        Spec("f8_zstd",       (64, 64),      (16, 16),     "float64", 0.0,          3, 0xC0FFEE03),
        Spec("u16_3d",        (3, 4, 5),     (2, 2, 3),    "uint16",  0,            0, 0xC0FFEE04),
        Spec("i64_1d",        (24,),         (7,),         "int64",   -1,           0, 0xC0FFEE05),
        Spec("bool_1d",       (50,),         (13,),        "bool",    False,        0, 0xC0FFEE06),
        Spec("f8_edge_fill",  (17, 13),      (8, 4),       "float64", 0.25,         0, 0xC0FFEE07),
        Spec("f16_identity",  (8, 8),        (4, 4),       "float16", 0.0,          0, 0xC0FFEE08),
        Spec("u8_zstd",       (30,),         (9,),         "uint8",   0,            3, 0xC0FFEE09),
        Spec("i32_4d",        (2, 3, 4, 5),  (2, 2, 2, 3), "int32",   -100,         0, 0xC0FFEE0A),
        Spec("f8_zstd_large", (100, 100),    (32, 32),     "float64", 1.5,          3, 0xC0FFEE0B),
        Spec("f8_nanfill",    (12,),         (5,),         "float64", float("nan"), 0, 0xC0FFEE0C),
    ]


def manifest_line(s: Spec) -> str:
    dims = " ".join(str(d) for d in s.shape)
    chs = " ".join(str(c) for c in s.chunk)
    return " ".join([
        s.name, str(s.ndim), dims, chs, str(s.dti),
        str(s.fillint()), hex(s.fill64bits()), str(s.zstd), hex(s.seed),
    ]).replace("  ", " ")


def make_args(s: Spec):
    from zarr.codecs import BytesCodec, ZstdCodec
    return dict(
        serializer=BytesCodec(endian="little"),
        compressors=ZstdCodec(level=s.zstd, checksum=False) if s.zstd else (),
    )


def mode_write(store: str):
    os.makedirs(store, exist_ok=True)
    expected = {}
    for s in specs():
        name = s.name + "_py"
        kwargs = make_args(s)
        arr = zarr.create_array(
            store,
            name=name,
            shape=s.shape,
            dtype=s.dtype,
            chunks=s.chunk,
            fill_value=s.fill,
            zarr_format=3,
            overwrite=True,
            write_data=False,
            **kwargs,
        )
        arr[...] = nest_values(s.flat_values(), s.shape)
        expected[name] = fnv1a64(s.raw_bytes())
    with open(os.path.join(store, "zarr.json"), "w", encoding="utf-8") as f:
        json.dump({"attributes": {}, "zarr_format": 3, "node_type": "group"}, f)
    with open(os.path.join(store, "manifest.txt"), "w", encoding="utf-8") as f:
        for s in specs():
            f.write(manifest_line(s) + "\n")
    with open(os.path.join(store, "expected_py_hashes.json"), "w", encoding="utf-8") as f:
        json.dump(expected, f, indent=1)
    print(f"wrote {len(specs())} reference arrays to {store}")


def mode_verify(store: str, fixtures: str):
    with open(os.path.join(store, "manifest.txt"), encoding="utf-8") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    with open(os.path.join(store, "expected_py_hashes.json"), encoding="utf-8") as f:
        expected_py = {k: int(v) for k, v in json.load(f).items()}
    with open(os.path.join(store, "c_hashes.json"), encoding="utf-8") as f:
        c_hashes = {k: int(v) for k, v in json.load(f).items()}
    with open(os.path.join(store, "c_expected.json"), encoding="utf-8") as f:
        c_expected = {k: int(v) for k, v in json.load(f).items()}

    fails = 0
    for ln in lines:
        t = ln.split()
        name, ndim = t[0], int(t[1])
        dims = [int(x) for x in t[2:2 + ndim]]
        chs = [int(x) for x in t[2 + ndim:2 + 2 * ndim]]
        dti, fillint, fillbits, zstd, _seed = (
            int(t[2 + 2 * ndim]), int(t[3 + 2 * ndim]),
            int(t[4 + 2 * ndim], 16), int(t[5 + 2 * ndim]), int(t[6 + 2 * ndim], 16))
        dt = DTYPE_ORDER[dti]
        is_float = dt.startswith("float")
        fill = struct.unpack("<d", struct.pack("<Q", fillbits))[0] if is_float else fillint

        cname = name + "_c"
        arr = zarr.open(os.path.join(store, cname), mode="r")

        d = arr[...]
        got = fnv1a64(d.astype(dt).tobytes())
        want = c_expected[cname]
        if got != want:
            fails += 1
            print(f"  [DATA MISMATCH C->py] {cname}: fnv {got:#x} != {want:#x}")

        pkey = name + "_py"
        got2 = c_hashes[pkey]
        want2 = expected_py[pkey]
        if got2 != want2:
            fails += 1
            print(f"  [DATA MISMATCH py->C] {pkey}: C read {got2:#x}, expected {want2:#x}")

        with open(os.path.join(store, cname, "zarr.json"), encoding="utf-8") as f:
            md = json.load(f)
        mshape = tuple(md["shape"])
        mchunk = tuple(md["chunk_grid"]["configuration"]["chunk_shape"])
        mdt = md["data_type"]
        mcodecs = [c["name"] for c in md["codecs"]]
        mfill = md["fill_value"]
        if isinstance(mfill, str) and mfill == "NaN":
            mfill = float("nan")
        okm = (
            mshape == tuple(dims)
            and mchunk == tuple(chs)
            and mdt == dt
            and mcodecs == ["bytes"] + (["zstd"] if zstd else [])
            and (math.isnan(mfill) if (is_float and math.isnan(fill)) else (mfill == fill))
        )
        if not okm:
            fails += 1
            print(
                f"  [META MISMATCH] {cname}: shape={mshape} chunk={mchunk} "
                f"dtype={mdt} codecs={mcodecs} fill={mfill!r}"
            )

        if is_float and math.isnan(fill):
            if not (isinstance(mfill, float) and math.isnan(mfill)):
                fails += 1
                print(f"  [NAN FILL LOST] {cname}: metadata fill {mfill!r}")

    for gname in ("f8_identity_c", "f8_zstd_c"):
        gold = os.path.join(fixtures, gname + ".zarr.json")
        live = os.path.join(store, gname, "zarr.json")
        if os.path.exists(gold):
            if open(gold, "rb").read() != open(live, "rb").read():
                fails += 1
                print(f"  [GOLDEN MISMATCH] {gname} metadata drifted")

    if fails == 0:
        print(f"CONFORMANCE OK: {len(lines)} arrays bit-identical in both directions (C <-> zarr-python)")
        return 0
    print(f"CONFORMANCE FAILED: {fails} problems")
    return 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: ref_zarr_conformance.py <write|verify> <store_dir>")
        sys.exit(2)
    mode, store = sys.argv[1], sys.argv[2]
    if mode == "write":
        mode_write(store)
    elif mode == "verify":
        fixtures = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h5_fixtures")
        sys.exit(mode_verify(store, fixtures))
    else:
        print("unknown mode")
        sys.exit(2)

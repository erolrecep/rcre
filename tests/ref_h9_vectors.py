#!/usr/bin/env python3
"""H9 golden fixture generator (pure Python stdlib — zero external dependencies).

Produces tests/fixtures/h9_poisson3d_reference.txt: the 3-D Poisson
solution (7-point Dirichlet stencil, h=1, zero boundary) on the
irregular 33x31x29 grid for the fixed LCG RHS used by tests/test_h9.c
(seed 0x424242). Uses direct separable 1-D DST-I per axis with the
exact discrete eigenvalue divide.
"""
import math
import os


def lcg01_list(n: int, seed: int) -> list[float]:
    mask = 0xFFFFFFFFFFFFFFFF
    st = seed
    out = [0.0] * n
    for i in range(n):
        st = (st * 6364136223846793005 + 1442695040888963407) & mask
        out[i] = ((st >> 11) & ((1 << 53) - 1)) / 9007199254740992.0
    return out


def dst1_1d(vec: list[float], sin_tbl: list[list[float]]) -> list[float]:
    n = len(vec)
    out = [0.0] * n
    for k in range(n):
        row = sin_tbl[k]
        s = 0.0
        for j in range(n):
            s += vec[j] * row[j]
        out[k] = s
    return out


def make_sin_table(n: int) -> list[list[float]]:
    denom = n + 1
    return [
        [math.sin(math.pi * (j + 1) * (k + 1) / denom) for j in range(n)]
        for k in range(n)
    ]


def transform_axis(u: list[float], ny: int, nz: int, nx: int, axis: int, sin_tbl: list[list[float]]) -> None:
    if axis == 2:
        for j in range(ny):
            for k in range(nz):
                base = (j * nz + k) * nx
                res = dst1_1d(u[base : base + nx], sin_tbl)
                u[base : base + nx] = res
    elif axis == 1:
        for j in range(ny):
            for i in range(nx):
                line = [u[(j * nz + k) * nx + i] for k in range(nz)]
                res = dst1_1d(line, sin_tbl)
                for k in range(nz):
                    u[(j * nz + k) * nx + i] = res[k]
    else:
        for k in range(nz):
            for i in range(nx):
                line = [u[(j * nz + k) * nx + i] for j in range(ny)]
                res = dst1_1d(line, sin_tbl)
                for j in range(ny):
                    u[(j * nz + k) * nx + i] = res[j]


def poisson3d(b: list[float], nx: int, ny: int, nz: int) -> list[float]:
    w = list(b)
    tx = make_sin_table(nx)
    ty = make_sin_table(ny)
    tz = make_sin_table(nz)
    transform_axis(w, ny, nz, nx, 2, tx)
    transform_axis(w, ny, nz, nx, 1, ty)
    transform_axis(w, ny, nz, nx, 0, tz)

    ly = [2.0 - 2.0 * math.cos(math.pi * (j + 1) / (ny + 1)) for j in range(ny)]
    lz = [2.0 - 2.0 * math.cos(math.pi * (k + 1) / (nz + 1)) for k in range(nz)]
    lx = [2.0 - 2.0 * math.cos(math.pi * (i + 1) / (nx + 1)) for i in range(nx)]
    for j in range(ny):
        for k in range(nz):
            base = (j * nz + k) * nx
            lyz = ly[j] + lz[k]
            for i in range(nx):
                w[base + i] /= lyz + lx[i]

    transform_axis(w, ny, nz, nx, 0, tz)
    transform_axis(w, ny, nz, nx, 1, ty)
    transform_axis(w, ny, nz, nx, 2, tx)
    scale = (2.0 / (nx + 1)) * (2.0 / (ny + 1)) * (2.0 / (nz + 1))
    return [v * scale for v in w]


def main() -> None:
    nx, ny, nz = 33, 31, 29
    n3 = nx * ny * nz
    b = [v * 2.0 - 1.0 for v in lcg01_list(n3, 0x424242)]
    u = poisson3d(b, nx, ny, nz)
    out = os.path.join(os.path.dirname(__file__), "fixtures", "h9_poisson3d_reference.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for v in u:
            f.write(repr(v) + "\n")
    print(f"wrote {out} ({n3} values)")

    max_b = max(abs(v) for v in b)
    max_err = 0.0
    for j in range(ny):
        for k in range(nz):
            for i in range(nx):
                c = (j * nz + k) * nx + i
                au = 6.0 * u[c]
                if i > 0: au -= u[c - 1]
                if i + 1 < nx: au -= u[c + 1]
                if k > 0: au -= u[c - nx]
                if k + 1 < nz: au -= u[c + nx]
                if j > 0: au -= u[c - nz * nx]
                if j + 1 < ny: au -= u[c + nz * nx]
                err = abs(au - b[c])
                if err > max_err:
                    max_err = err
    rel = max_err / max_b
    print(f"stdlib self-check residual = {rel:.3e}")
    assert rel < 1e-12


if __name__ == "__main__":
    main()

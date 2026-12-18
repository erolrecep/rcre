/**
 * @file ops/qr.c
 * @brief `rm_qr_encode` — QR code generator (ISO/IEC 18004).
 *
 * Byte mode, versions 1..10, all four ECC levels, mask chosen by the ISO
 * penalty rules (N1..N4). The output is a 1-band 8-bit image: dark module =
 * 0, light = 255, with a configurable quiet zone (default 4) and pixel scale.
 *
 * Deterministic by construction: for a fixed (data, level) the standard's
 * mask-selection rule (lowest penalty, lowest pattern index on ties) yields
 * one unique matrix — the discrete-exact class (docs/exactness.md). No
 * threading: the largest supported matrix is 57x57 modules; the whole encode
 * fits in a few cache lines of stack work and a serial run is the honest one.
 *
 * The version tables (block structure, alignment positions) and the BCH
 * generators match ISO/IEC 18004:2015 Table 9 / Tables 1+5 and were verified
 * against the `qrcode` reference implementation (bit-exact on a
 * data x level sweep) — see tests/test_qr.c and the 0.5.0 session notes.
 */
#include "rcre_magick.h"

#include <stdatomic.h>
#include <string.h>

/* ----------------------------------------------------------- GF(256) math */

static uint8_t    gexp_t[512];
static uint8_t    glog_t[256];
static atomic_int gf_ready = 0;

static void gf_init(void)
{
    if (atomic_load_explicit(&gf_ready, memory_order_acquire))
        return;
    static atomic_flag lock = ATOMIC_FLAG_INIT;
    while (atomic_flag_test_and_set_explicit(&lock, memory_order_acquire))
        ;
    if (!atomic_load_explicit(&gf_ready, memory_order_relaxed)) {
        for (int i = 0; i < 8; i++)
            gexp_t[i] = (uint8_t)1 << i;
        for (int i = 8; i < 255; i++)
            gexp_t[i] = (uint8_t)(gexp_t[i - 4] ^ gexp_t[i - 5] ^
                                  gexp_t[i - 6] ^ gexp_t[i - 8]);
        for (int i = 0; i < 255; i++)
            gexp_t[i + 255] = gexp_t[i];
        for (int i = 0; i < 255; i++)
            glog_t[gexp_t[i]] = (uint8_t)i;      /* i = 0 gives glog(1) = 0 */
        atomic_store_explicit(&gf_ready, 1, memory_order_release);
    }
    atomic_flag_clear_explicit(&lock, memory_order_release);
}

static uint8_t gf_mul(uint8_t a, uint8_t b)
{
    if (a == 0 || b == 0)
        return 0;
    return gexp_t[glog_t[a] + glog_t[b]];
}

/* ------------------------------------------------------------------ tables */

/* One error-correction group: `nb` blocks of `tot` codewords with `dat`
 * data codewords each. A version/level is one or two such groups.
 * Source: ISO/IEC 18004 Table 9 (extracted from the `qrcode` reference
 * library's RS_BLOCK_TABLE, versions 1..10). */
typedef struct { int nb; int tot; int dat; } QrGroup;
typedef struct { QrGroup g0, g1; } QrBlockTab;

/* [version 0..9][L M Q H] */
static const QrBlockTab QR_BLOCKS[10][4] = {
    { {{1,26,19},{0,0,0}}, {{1,26,16},{0,0,0}}, {{1,26,13},{0,0,0}}, {{1,26,9},{0,0,0}} },
    { {{1,44,34},{0,0,0}}, {{1,44,28},{0,0,0}}, {{1,44,22},{0,0,0}}, {{1,44,16},{0,0,0}} },
    { {{1,70,55},{0,0,0}}, {{1,70,44},{0,0,0}}, {{2,35,17},{0,0,0}}, {{2,35,13},{0,0,0}} },
    { {{1,100,80},{0,0,0}}, {{2,50,32},{0,0,0}}, {{2,50,24},{0,0,0}}, {{4,25,9},{0,0,0}} },
    { {{1,134,108},{0,0,0}}, {{2,67,43},{0,0,0}}, {{2,33,15},{2,34,16}}, {{2,33,11},{2,34,12}} },
    { {{2,86,68},{0,0,0}}, {{4,43,27},{0,0,0}}, {{4,43,19},{0,0,0}}, {{4,43,15},{0,0,0}} },
    { {{2,98,78},{0,0,0}}, {{4,49,31},{0,0,0}}, {{2,32,14},{4,33,15}}, {{4,39,13},{1,40,14}} },
    { {{2,121,97},{0,0,0}}, {{2,60,38},{2,61,39}}, {{4,40,18},{2,41,19}}, {{4,40,14},{2,41,15}} },
    { {{2,146,116},{0,0,0}}, {{3,58,36},{2,59,37}}, {{4,36,16},{4,37,17}}, {{4,36,12},{4,37,13}} },
    { {{2,86,68},{2,87,69}}, {{4,69,43},{1,70,44}}, {{6,43,19},{2,44,20}}, {{6,43,15},{2,44,16}} },
};

/* Alignment pattern centers (Tables 1..5), index 0 = version 1. */
static const int QR_ALIGN[10][5] = {
    { 0 },
    { 6, 18 },
    { 6, 22 },
    { 6, 26 },
    { 6, 30 },
    { 6, 34 },
    { 6, 22, 38 },
    { 6, 24, 42 },
    { 6, 26, 46 },
    { 6, 28, 50 },
};
static const int QR_ALIGN_N[10] = { 0, 2, 2, 2, 2, 2, 3, 3, 3, 3 };

/* ISO format-info ECC nibbles (Table 17): L=01 M=00 Q=11 H=10. */
static const int QR_ECC_BITS[4] = { 1, 0, 3, 2 };

/* -------------------------------------------------------------------- BCH */

static int digit16(uint16_t v)
{
    int d = 0;
    while (v) { v >>= 1; d++; }
    return d;
}
static int digit32(uint32_t v)
{
    int d = 0;
    while (v) { v >>= 1; d++; }
    return d;
}

/* 15-bit format info: BCH(15,5), generator 0x537, XOR mask 0x5412. */
static uint16_t bch15(uint8_t data)
{
    uint16_t d = (uint16_t)data << 10;
    while (digit16(d) - digit16(0x537) >= 0)
        d = (uint16_t)(d ^ ((uint16_t)0x537 << (digit16(d) - digit16(0x537))));
    return (uint16_t)(((uint16_t)data << 10) | d) ^ (uint16_t)0x5412;
}

/* 18-bit version info (v >= 7): BCH(18,6), generator 0x1F25, no mask. */
static uint32_t bch18(uint8_t version)
{
    uint32_t d = (uint32_t)version << 12;
    while (digit32(d) - digit32(0x1F25) >= 0)
        d ^= (uint32_t)0x1F25 << (digit32(d) - digit32(0x1F25));
    return ((uint32_t)version << 12) | d;
}

/* ------------------------------------------------------------ bit writing */

#define QR_MAX_CW 346                       /* v10 total codewords */

typedef struct { uint8_t b[QR_MAX_CW]; int bit; } QrBits;

static void qbit(QrBits *bb, int v)
{
    if (v & 1)
        bb->b[bb->bit >> 3] |= (uint8_t)(0x80 >> (bb->bit & 7));
    bb->bit++;
}
static void qbits(QrBits *bb, uint32_t v, int n)
{
    for (int i = n - 1; i >= 0; i--)       /* MSB first */
        qbit(bb, (int)((v >> i) & 1));
}

/* --------------------------------------------------------------- RS blocks */

/* Block arrays are sized for the worst ISO 18004 case in v1..v10:
 * 8 RS blocks (v10 Q/H: 6+2), 97 data codewords per block (v8 L). */
#define QR_MAX_BLOCKS 8
#define QR_MAX_BLOCK_CW 97

static void rs_encode_block(const uint8_t *dc, int n, int e, uint8_t *out_ec)
{
    uint8_t reg[QR_MAX_BLOCK_CW];
    memset(reg, 0, (size_t)e);

    /* g(x) = prod_{i=0..e-1} (x + a^i), stored highest degree first, g[0] = 1.
     * Evaluated on the stack (e <= 30): takes ~30 iterations and eliminates
     * any shared mutable cache or locks, ensuring reentrancy. */
    uint8_t g[32] = { 1 };
    int deg = 0;
    for (int i = 0; i < e; i++) {
        for (int j = deg + 1; j > 0; j--)
            g[j] = (uint8_t)(g[j] ^ gf_mul(g[j - 1], (uint8_t)gexp_t[i]));
        deg++;
    }

    for (int i = 0; i < n; i++) {
        const uint8_t f = (uint8_t)(dc[i] ^ reg[0]);
        memmove(reg, reg + 1, (size_t)e - 1);
        reg[e - 1] = 0;
        if (f != 0)
            for (int j = 0; j < e; j++)
                reg[j] = (uint8_t)(reg[j] ^ gf_mul(g[j + 1], f));
    }
    memcpy(out_ec, reg, (size_t)e);
}

/* ---------------------------------------------------------------- masks --- */

static int qr_mask(int p, int i, int j)
{
    switch (p) {
    case 0: return (i + j) % 2 == 0;
    case 1: return i % 2 == 0;
    case 2: return j % 3 == 0;
    case 3: return (i + j) % 3 == 0;
    case 4: return (i / 2 + j / 3) % 2 == 0;
    case 5: return (i * j) % 2 + (i * j) % 3 == 0;
    case 6: return ((i * j) % 2 + (i * j) % 3) % 2 == 0;
    default: return ((i * j) % 3 + (i + j) % 2) % 2 == 0;
    }
}

/* ISO penalty rules (penalty N1..N4), values per the standard. */
static int qr_penalty(const uint8_t *m, int mc)
{
    int score = 0;

    /* N1: runs of >= 5 same-color modules, in rows and columns: ISO N1 =
     * 3 + 1 per extra module = (len - 2) per run. */
    {
        for (int dir = 0; dir < 2; dir++) {
            for (int line = 0; line < mc; line++) {
                int prev = -1, len = 0;
                for (int k = 0; k <= mc; k++) {
                    int v = (k < mc) ? (dir ? (int)m[(size_t)line * mc + k]
                                            : (int)m[(size_t)k * mc + line]) : -2;
                    if (v == prev) {
                        len++;
                    } else {
                        if (prev >= 0 && len >= 5)
                            score += (len - 2);
                        prev = v;
                        len = 1;
                    }
                }
            }
        }
    }

    /* N2: 3 per same-color 2x2 block. */
    for (int i = 0; i + 1 < mc; i++)
        for (int j = 0; j + 1 < mc; j++) {
            const uint8_t v = m[(size_t)i * mc + j];
            if (m[(size_t)i * mc + j + 1] == v &&
                m[(size_t)(i + 1) * mc + j] == v &&
                m[(size_t)(i + 1) * mc + j + 1] == v)
                score += 3;
        }

    /* N3: 40 per 1:1:3:1:1 finder-like pattern with a 4-module light
     * margin on either side (11-module windows, both polarities):
     *   1 0 1 1 1 0 1 0 0 0 0   and its mirror 0 0 0 0 1 0 1 1 1 0 1 */
    for (int dir = 0; dir < 2; dir++) {
        for (int line = 0; line < mc; line++) {
            if (dir && line + 10 >= mc)
                break;                        /* column windows end within the matrix */
            const int kend = dir ? mc : mc - 10;
            for (int k = 0; k < kend; k++) {
                int g11[11];
                for (int t = 0; t < 11; t++)
                    g11[t] = dir ? (int)m[(size_t)(line + t) * mc + k]
                                 : (int)m[(size_t)line * mc + k + t];
                const int pat_a = (g11[0] && !g11[1] && g11[2] && g11[3] && g11[4] &&
                                   !g11[5] && g11[6] && !g11[7] && !g11[8] && !g11[9] &&
                                   !g11[10]);
                const int pat_b = (!g11[0] && !g11[1] && !g11[2] && !g11[3] && g11[4] &&
                                   !g11[5] && g11[6] && g11[7] && g11[8] && !g11[9] &&
                                   g11[10]);
                if (pat_a || pat_b)
                    score += 40;
            }
        }
    }

    /* N4: 10 per 5% step away from 50% dark. */
    int dark = 0;
    for (int i = 0; i < mc * mc; i++)
        dark += (int)m[i];
    int pct = (dark * 100) / (mc * mc);
    score += (pct > 50 ? pct - 50 : 50 - pct) / 5 * 10;

    return score;
}

/* ------------------------------------------------------------ matrix build */

#define QR_MAX_MC 57                        /* v10: 10*4 + 17 */

/* Place the 15 format-info bits for (ecc, mask) into `m` (mc x mc).
 * `func` already marks the format cells. */
static void qr_put_format(uint8_t *m, int mc, int ecc_bit, int mask)
{
    const uint16_t bits = bch15((uint8_t)((ecc_bit << 3) | mask));
    for (int i = 0; i < 15; i++) {
        const int b = (bits >> i) & 1;
        /* vertical copy along column 8 */
        int row = (i < 6) ? i : (i < 8 ? i + 1 : mc - 15 + i);
        m[(size_t)row * mc + 8] = (uint8_t)b;
        /* horizontal copy along row 8. Bit 8 sits at (8,7) — the cell just
         * left of the always-dark module; bit i>=9 continues 5..0. */
        int col = (i < 8) ? mc - i - 1 : (i == 8 ? 7 : 15 - i - 1);
        m[(size_t)8 * mc + col] = (uint8_t)b;
    }
    m[(size_t)(mc - 8) * mc + 8] = 1;        /* fixed dark module */
}

static void qr_put_version(uint8_t *m, int mc, uint8_t version)
{
    const uint32_t bits = bch18(version);
    for (int i = 0; i < 18; i++) {
        const int b = (bits >> i) & 1;
        m[(size_t)(i / 3) * mc + (size_t)(i % 3) + (mc - 11)] = (uint8_t)b;
        m[(size_t)((size_t)(i % 3) + (mc - 11)) * mc + (i / 3)] = (uint8_t)b;
    }
}

/* Zigzag data placement (identical to the reference map_data): columns
 * right-to-left in pairs, skipping column 6, alternating row direction. */
static void qr_map_data(uint8_t *m, const uint8_t *func, int mc,
                        const uint8_t *data, int nbytes, int mask)
{
    int inc = -1, row = mc - 1, bitIndex = 7, byteIndex = 0;
    for (int col = mc - 1; col >= 1; col -= 2) {
        if (col == 6)
            col -= 1;                        /* skip the timing column */
        for (;;) {
            for (int c = col; c >= col - 1; c--) {
                if (!func[(size_t)row * mc + c]) {
                    int dark = 0;
                    if (byteIndex < nbytes)
                        dark = ((data[byteIndex] >> bitIndex) & 1);
                    if (qr_mask(mask, row, c))
                        dark ^= 1;
                    m[(size_t)row * mc + c] = (uint8_t)dark;
                    bitIndex--;
                    if (bitIndex == -1) {
                        byteIndex++;
                        bitIndex = 7;
                    }
                }
            }
            row += inc;
            if (row < 0 || row >= mc) {
                row -= inc;
                inc = -inc;
                break;
            }
        }
    }
}

/* Base (unmasked) function-module map: finders + separators, timing,
 * alignment, format/version areas. `func` = 1 where a module is fixed. */
static void qr_build_base(uint8_t *func, uint8_t *m, int mc, int version)
{
    memset(func, 0, (size_t)mc * mc);
    memset(m, 0, (size_t)mc * mc);

    /* finder patterns (7x7) + 1-module white separator, at the three
     * corners; the 8x8 placement loop clamps at the matrix edges. */
    const int corners[3][2] = { {0, 0}, {mc - 7, 0}, {0, mc - 7} };
    for (int k = 0; k < 3; k++) {
        for (int r = -1; r <= 7; r++) {
            for (int c = -1; c <= 7; c++) {
                const int rr = corners[k][0] + r, cc = corners[k][1] + c;
                if (rr < 0 || rr >= mc || cc < 0 || cc >= mc)
                    continue;
                func[(size_t)rr * mc + cc] = 1;
                const int dark = (r >= 0 && r <= 6 && (c == 0 || c == 6)) ||
                                 (c >= 0 && c <= 6 && (r == 0 || r == 6)) ||
                                 (r >= 2 && r <= 4 && c >= 2 && c <= 4);
                m[(size_t)rr * mc + cc] = (uint8_t)dark;
            }
        }
    }

    /* timing patterns (row 6 / column 6) */
    for (int k = 8; k < mc - 8; k++) {
        func[(size_t)6 * mc + k] = 1;
        func[(size_t)k * mc + 6] = 1;
        m[(size_t)6 * mc + k] = (uint8_t)(k % 2 == 0);
        m[(size_t)k * mc + 6] = (uint8_t)(k % 2 == 0);
    }

    /* alignment patterns (5x5) at the version's center grid. ISO rule:
     * skip only the three centers that collide with finder patterns —
     * (6,6), (6,last), (last,6). Centers on the timing row/column are
     * placed normally (their overlap with the timing line is harmless). */
    const int *pos = QR_ALIGN[version - 1];
    const int np = QR_ALIGN_N[version - 1];
    for (int i = 0; i < np; i++)
        for (int j = 0; j < np; j++) {
            if ((i == 0 && j == 0) || (i == 0 && j == np - 1) ||
                (i == np - 1 && j == 0))
                continue;
            for (int r = -2; r <= 2; r++)
                for (int c = -2; c <= 2; c++) {
                    const int dark = (r == -2 || r == 2 || c == -2 || c == 2 ||
                                      (r == 0 && c == 0));
                    func[(size_t)(pos[i] + r) * mc + (pos[j] + c)] = 1;
                    m[(size_t)(pos[i] + r) * mc + (pos[j] + c)] = (uint8_t)dark;
                }
        }

    /* format info areas (both copies) — values set per mask candidate */
    for (int i = 0; i < 15; i++) {
        const int vrow = (i < 6) ? i : (i < 8 ? i + 1 : mc - 15 + i);
        func[(size_t)vrow * mc + 8] = 1;
        const int hcol = (i < 8) ? mc - i - 1 : (i == 8 ? 7 : 15 - i - 1);
        func[(size_t)8 * mc + hcol] = 1;
    }
    func[(size_t)(mc - 8) * mc + 8] = 1;
    m[(size_t)(mc - 8) * mc + 8] = 1;         /* fixed dark module */

    /* version info areas (v >= 7) — mask-independent */
    if (version >= 7) {
        for (int i = 0; i < 18; i++) {
            func[(size_t)(i / 3) * mc + (size_t)(i % 3) + (mc - 11)] = 1;
            func[(size_t)((size_t)(i % 3) + (mc - 11)) * mc + (i / 3)] = 1;
        }
        qr_put_version(m, mc, (uint8_t)version);
    }
}

/* ------------------------------------------------------------------- main */

RM_Status rm_qr_encode(const char *text, size_t len,
                       RM_QREcc ecc_enum, uint32_t scale,
                       uint32_t quiet_zone_u, RM_Image *out)
{
    const unsigned char *data = (const unsigned char *)text;
    const int ecc = (int)ecc_enum;
    const int quiet_zone = (int)quiet_zone_u;
    if (!out || !data || len == 0 || len > 1024 ||
        ecc < 0 || ecc > 3 || quiet_zone < 0 || quiet_zone > 32 ||
        scale < 1 || scale > 64)
        return RM_ERR_ARG;

    gf_init();

    /* version: smallest v whose byte-mode budget fits the payload
     * (4 mode bits + 8/16 length bits + 8*len data bits) */
    int version = 0;
    for (int v = 1; v <= 10 && !version; v++) {
        const QrBlockTab *t = &QR_BLOCKS[v - 1][ecc];
        int data_cw = t->g0.dat * t->g0.nb + t->g1.dat * t->g1.nb;
        const int need = 4 + (v < 10 ? 8 : 16) + (int)len * 8;
        if (need <= data_cw * 8)
            version = v;
    }
    if (!version)
        return RM_ERR_ARG;                  /* longer than v10 holds */

    const QrBlockTab *t = &QR_BLOCKS[version - 1][ecc];
    const int data_cw = t->g0.dat * t->g0.nb + t->g1.dat * t->g1.nb;

    /* 1. bit stream: mode 0100, length, payload, terminator, pad bytes */
    QrBits bb = { 0 };
    qbits(&bb, 4, 4);                         /* byte mode */
    qbits(&bb, (uint32_t)len, version < 10 ? 8 : 16);
    for (size_t i = 0; i < len; i++)
        qbits(&bb, data[i], 8);
    const int bit_limit = data_cw * 8;
    for (int term = 0; term < 4 && bb.bit < bit_limit; term++)
        qbit(&bb, 0);                         /* up to 4 termination zeros */
    if ((bb.bit & 7) != 0)
        while ((bb.bit & 7) != 0)
            qbit(&bb, 0);                     /* byte alignment */
    for (int i = 0; bb.bit < bit_limit; i++)
        qbits(&bb, (i % 2 == 0) ? 0xEC : 0x11, 8);


    /* 2. split into RS blocks, encode EC */
    uint8_t dcdata[QR_MAX_BLOCKS][QR_MAX_BLOCK_CW];
    uint8_t ecdata[QR_MAX_BLOCKS][QR_MAX_BLOCK_CW];
    int nblocks = 0, maxdc = 0, maxec = 0;
    int off = 0;
    const QrGroup *groups[2] = { &t->g0, &t->g1 };
    for (int g = 0; g < 2 && groups[g]->nb; g++) {
        const QrGroup *gr = groups[g];
        for (int b = 0; b < gr->nb; b++, nblocks++) {
            memcpy(dcdata[nblocks], bb.b + off, (size_t)gr->dat);
            off += gr->dat;
            const int ec = gr->tot - gr->dat;
            rs_encode_block(dcdata[nblocks], gr->dat, ec, ecdata[nblocks]);
            maxdc = gr->dat > maxdc ? gr->dat : maxdc;
            maxec = ec > maxec ? ec : maxec;
        }
    }

    /* 3. interleave: data codewords across blocks, then EC codewords */
    uint8_t stream[QR_MAX_CW];
    int p = 0;
    for (int i = 0; i < maxdc; i++)
        for (int b = 0; b < nblocks; b++)
            if (i < groups[(b < t->g0.nb) ? 0 : 1]->dat)
                stream[p++] = dcdata[b][i];
    for (int i = 0; i < maxec; i++)
        for (int b = 0; b < nblocks; b++)
            stream[p++] = ecdata[b][i];


    /* 4. matrix: base modules, then mask selection by ISO penalty */
    const int mc = version * 4 + 17;
    uint8_t func[QR_MAX_MC * QR_MAX_MC];
    uint8_t base[QR_MAX_MC * QR_MAX_MC];
    uint8_t best[QR_MAX_MC * QR_MAX_MC];
    qr_build_base(func, base, mc, version);

    int best_score = 0, best_mask = 0;
    for (int mask = 0; mask < 8; mask++) {
        uint8_t cand[QR_MAX_MC * QR_MAX_MC];
        memcpy(cand, base, (size_t)mc * mc);
        qr_put_format(cand, mc, QR_ECC_BITS[ecc], mask);
        qr_map_data(cand, func, mc, stream, p, mask);
        const int score = qr_penalty(cand, mc);
        /* lowest penalty wins; ties keep the lower pattern index (ISO) */
        if (mask == 0 || score < best_score) {
            best_score = score;
            best_mask = mask;
            memcpy(best, cand, (size_t)mc * mc);
        }
    }

    /* 5. emit: quiet zone + scale. dark = 0.0f, light = 1.0f */
    const uint32_t dim = (uint32_t)mc + (uint32_t)quiet_zone * 2U;
    const uint32_t px_dim = dim * scale;
    RM_Status st = rm_image_create(out, px_dim, px_dim, 1, 8);
    if (st != RM_OK)
        return st;
    out->colorspace = RM_CS_GRAY;
    for (uint32_t y = 0; y < px_dim; y++) {
        const int my = (int)(y / scale) - quiet_zone;
        for (uint32_t x = 0; x < px_dim; x++) {
            const int mx = (int)(x / scale) - quiet_zone;
            const int dark = (my >= 0 && my < mc && mx >= 0 && mx < mc)
                             ? (int)best[(size_t)my * mc + mx] : 0;
            const float v = dark ? 0.0f : 1.0f;
            float *p = out->data + ((size_t)y * px_dim + x) * 4U;
            p[0] = v; p[1] = v; p[2] = v; p[3] = 1.0f;
        }
    }
    (void)best_mask;
    return RM_OK;
}

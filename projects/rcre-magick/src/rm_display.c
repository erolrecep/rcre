/**
 * @file rm_display.c
 * @brief Terminal image preview: ANSI 256-color half-blocks, Kitty & Sixel protocols.
 */

#include "rcre_magick.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint8_t f_to_u8(float v) {
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    return (uint8_t)floorf(v * 255.0f + 0.5f);
}

static int rgb_to_256(uint8_t r, uint8_t g, uint8_t b) {
    uint8_t mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    uint8_t mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    if ((uint32_t)(mx - mn) <= 16U) {
        uint32_t v = ((uint32_t)r + g + b) / 3U;
        return 232 + (int)((v * 23U + 127U) / 255U);
    }
    uint32_t r5 = ((uint32_t)r * 5U + 127U) / 255U;
    uint32_t g5 = ((uint32_t)g * 5U + 127U) / 255U;
    uint32_t b5 = ((uint32_t)b * 5U + 127U) / 255U;
    return 16 + 36 * (int)r5 + 6 * (int)g5 + (int)b5;
}

static void base64_write(const uint8_t* data, size_t len, FILE* out) {
    static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i = 0;
    while (i + 2 < len) {
        uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8) | data[i + 2];
        fputc(B64[(v >> 18) & 63], out);
        fputc(B64[(v >> 12) & 63], out);
        fputc(B64[(v >> 6) & 63], out);
        fputc(B64[v & 63], out);
        i += 3;
    }
    if (i < len) {
        uint32_t v = ((uint32_t)data[i] << 16) | (i + 1 < len ? ((uint32_t)data[i + 1] << 8) : 0U);
        fputc(B64[(v >> 18) & 63], out);
        fputc(B64[(v >> 12) & 63], out);
        fputc((i + 1 < len) ? B64[(v >> 6) & 63] : '=', out);
        fputc('=', out);
    }
}

static RM_Status display_ansi(const RM_Image* img, uint32_t max_cols) {
    uint32_t dw = img->w < max_cols ? img->w : max_cols;
    uint32_t dh = (uint32_t)(((double)img->h * (double)dw) / (double)img->w);
    if (dh < 2) dh = 2;
    if (dh & 1U) dh++;

    RM_Image scaled;
    RM_Status st = rm_op_resize(img, &scaled, dw, dh, RM_FILTER_BOX, nullptr, nullptr);
    if (st != RM_OK) return st;

    for (uint32_t y = 0; y < dh; y += 2) {
        for (uint32_t x = 0; x < dw; ++x) {
            const float* pt = scaled.data + ((size_t)y * dw + x) * 4U;
            const float* pb = scaled.data + ((size_t)(y + 1) * dw + x) * 4U;
            int ct = rgb_to_256(f_to_u8(pt[0]), f_to_u8(pt[1]), f_to_u8(pt[2]));
            int cb = rgb_to_256(f_to_u8(pb[0]), f_to_u8(pb[1]), f_to_u8(pb[2]));
            printf("\x1b[38;5;%d;48;5;%dm\xe2\x96\x80", ct, cb);
        }
        printf("\x1b[0m\n");
    }
    rm_image_destroy(&scaled);
    return RM_OK;
}

static RM_Status display_kitty(const RM_Image* img, uint32_t max_cols) {
    uint32_t target_w = max_cols * 8U;
    uint32_t dw = img->w < target_w ? img->w : target_w;
    uint32_t dh = (uint32_t)(((double)img->h * (double)dw) / (double)img->w);
    if (dh == 0) dh = 1;

    RM_Image scaled;
    RM_Status st = rm_op_resize(img, &scaled, dw, dh, RM_FILTER_TRIANGLE, nullptr, nullptr);
    if (st != RM_OK) return st;
    size_t n = (size_t)dw * dh * 4U;
    uint8_t* rgba = (uint8_t*)malloc(n);
    if (!rgba) { rm_image_destroy(&scaled); return RM_ERR_MEMORY; }
    st = rm_image_to_u8(&scaled, rgba, 4);
    rm_image_destroy(&scaled);
    if (st != RM_OK) { free(rgba); return st; }

    /* Chunked Kitty graphics protocol (f=32 RGBA, a=T transmit & display) */
    const size_t chunk = 3072U;
    for (size_t off = 0; off < n; off += chunk) {
        size_t len = (n - off > chunk) ? chunk : (n - off);
        int more = (off + len < n) ? 1 : 0;
        if (off == 0) printf("\x1b_Ga=T,f=32,s=%u,v=%u,m=%d;", dw, dh, more);
        else          printf("\x1b_Gm=%d;", more);
        base64_write(rgba + off, len, stdout);
        printf("\x1b\\");
    }
    printf("\n");
    fflush(stdout);
    free(rgba);
    return RM_OK;
}

static RM_Status display_sixel(const RM_Image* img, uint32_t max_cols) {
    uint32_t target_w = max_cols * 6U;
    uint32_t dw = img->w < target_w ? img->w : target_w;
    uint32_t dh = (uint32_t)(((double)img->h * (double)dw) / (double)img->w);
    if (dh == 0) dh = 1;

    RM_Image scaled;
    RM_Status st = rm_op_resize(img, &scaled, dw, dh, RM_FILTER_BOX, nullptr, nullptr);
    if (st != RM_OK) return st;

    /* 6x6x6 = 216-color Sixel palette */
    printf("\x1bPq\"1;1;%u;%u", dw, dh);
    for (int r = 0; r < 6; ++r)
        for (int g = 0; g < 6; ++g)
            for (int b = 0; b < 6; ++b)
                printf("#%d;2;%d;%d;%d", r * 36 + g * 6 + b, r * 20, g * 20, b * 20);

    uint8_t* idx = (uint8_t*)malloc((size_t)dw * dh);
    if (!idx) { rm_image_destroy(&scaled); return RM_ERR_MEMORY; }
    for (size_t i = 0; i < (size_t)dw * dh; ++i) {
        const float* p = scaled.data + i * 4U;
        int r = (int)floorf(fmaxf(0.0f, fminf(1.0f, p[0])) * 5.0f + 0.5f);
        int g = (int)floorf(fmaxf(0.0f, fminf(1.0f, p[1])) * 5.0f + 0.5f);
        int b = (int)floorf(fmaxf(0.0f, fminf(1.0f, p[2])) * 5.0f + 0.5f);
        idx[i] = (uint8_t)(r * 36 + g * 6 + b);
    }
    rm_image_destroy(&scaled);

    uint8_t used[216];
    for (uint32_t y0 = 0; y0 < dh; y0 += 6) {
        memset(used, 0, sizeof(used));
        for (uint32_t dy = 0; dy < 6 && y0 + dy < dh; ++dy)
            for (uint32_t x = 0; x < dw; ++x)
                used[idx[(size_t)(y0 + dy) * dw + x]] = 1;
        bool first = true;
        for (int c = 0; c < 216; ++c) {
            if (!used[c]) continue;
            if (!first) putchar('$');
            first = false;
            printf("#%d", c);
            for (uint32_t x = 0; x < dw; ++x) {
                uint8_t mask = 0;
                for (uint32_t dy = 0; dy < 6 && y0 + dy < dh; ++dy) {
                    if (idx[(size_t)(y0 + dy) * dw + x] == (uint8_t)c) mask |= (uint8_t)(1U << dy);
                }
                putchar((char)(63 + mask));
            }
        }
        putchar('-');
    }
    printf("\x1b\\\n");
    fflush(stdout);
    free(idx);
    return RM_OK;
}

RM_Status rm_display_terminal(const RM_Image* img, RM_DisplayProto proto, uint32_t max_cols) {
    if (!img || !img->data) return RM_ERR_ARG;
    if (max_cols == 0) max_cols = 80;
    if (proto == RM_DISP_AUTO) {
        const char* term = getenv("TERM");
        const char* kitty = getenv("KITTY_WINDOW_ID");
        if (kitty || (term && strstr(term, "kitty"))) proto = RM_DISP_KITTY;
        else proto = RM_DISP_ANSI;
    }
    if (proto == RM_DISP_KITTY) return display_kitty(img, max_cols);
    if (proto == RM_DISP_SIXEL) return display_sixel(img, max_cols);
    return display_ansi(img, max_cols);
}

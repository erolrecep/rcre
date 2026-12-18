/**
 * @file rm_codec.c
 * @brief Image Codecs & Optional High-Speed Delegates.
 *
 * Zero-dependency defaults (always compiled, works in WASM):
 *   - null: sink (explicit codec-free sink for honest kernel benchmarking)
 *   - 8-bit & 16-bit PNM (P5 PGM, P6 PPM)
 *   - RCRE built-in BMP, PNG, baseline JPEG (rcre_codec.h)
 *
 * Opt-in native delegates (enabled via `make delegates`):
 *   - RM_WITH_LIBPNG  : 8/16-bit libpng read/write
 *   - RM_WITH_LIBJPEG : libjpeg-turbo read/write (auto-falls back to RCRE codec on write error)
 *   - RM_WITH_LIBTIFF : 8/16-bit LZW libtiff read/write (PHOTOMETRIC before SAMPLESPERPIXEL)
 *   - RM_WITH_LIBWEBP : WebP read/write
 */

#include "rcre_magick.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef RM_WITH_LIBPNG
#include <png.h>
#endif
#ifdef RM_WITH_LIBJPEG
#include <jpeglib.h>
#include <setjmp.h>
#endif
#ifdef RM_WITH_LIBTIFF
#include <tiffio.h>
#endif
#ifdef RM_WITH_LIBWEBP
#include <webp/decode.h>
#include <webp/encode.h>
#endif

const char* rm_delegates_info(void) {
    return "builtin(null,pnm8/16,bmp,png,jpeg)"
#ifdef RM_WITH_LIBPNG
           " +libpng"
#endif
#ifdef RM_WITH_LIBJPEG
           " +libjpeg"
#endif
#ifdef RM_WITH_LIBTIFF
           " +libtiff"
#endif
#ifdef RM_WITH_LIBWEBP
           " +libwebp"
#endif
        ;
}

static bool has_ext_ci(const char* path, const char* ext) {
    size_t pl = strlen(path), el = strlen(ext);
    if (pl < el) return false;
    const char* s = path + pl - el;
    for (size_t i = 0; i < el; ++i) {
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)ext[i])) return false;
    }
    return true;
}

/* ------------------------------------------------------------------------- */
/* 8-bit & 16-bit PNM (P5 PGM, P6 PPM)                                       */
/* ------------------------------------------------------------------------- */

static bool pnm_next_tok(FILE* fp, char* buf, size_t cap) {
    int c;
    for (;;) {
        c = fgetc(fp);
        if (c == EOF) return false;
        if (c == '#') {
            while ((c = fgetc(fp)) != EOF && c != '\n') {}
            continue;
        }
        if (!isspace(c)) break;
    }
    size_t n = 0;
    do {
        if (n + 1 < cap) buf[n++] = (char)c;
        c = fgetc(fp);
    } while (c != EOF && !isspace(c) && c != '#');
    if (c == '#') {
        while ((c = fgetc(fp)) != EOF && c != '\n') {}
    }
    buf[n] = '\0';
    return n > 0;
}

static RM_Status load_pnm(const char* path, RM_Image* out) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return RM_ERR_IO;
    char tok[64];
    if (!pnm_next_tok(fp, tok, sizeof(tok))) { fclose(fp); return RM_ERR_FORMAT; }
    int ch = 0;
    if (strcmp(tok, "P5") == 0) ch = 1;
    else if (strcmp(tok, "P6") == 0) ch = 3;
    else { fclose(fp); return RM_ERR_FORMAT; }

    uint32_t w = 0, h = 0, maxval = 0;
    if (!pnm_next_tok(fp, tok, sizeof(tok))) { fclose(fp); return RM_ERR_FORMAT; }
    w = (uint32_t)strtoul(tok, nullptr, 10);
    if (!pnm_next_tok(fp, tok, sizeof(tok))) { fclose(fp); return RM_ERR_FORMAT; }
    h = (uint32_t)strtoul(tok, nullptr, 10);
    if (!pnm_next_tok(fp, tok, sizeof(tok))) { fclose(fp); return RM_ERR_FORMAT; }
    maxval = (uint32_t)strtoul(tok, nullptr, 10);
    if (w == 0 || h == 0 || maxval == 0 || maxval > 65535U) { fclose(fp); return RM_ERR_FORMAT; }

    size_t nsamples = (size_t)w * h * (size_t)ch;
    RM_Status st = RM_ERR_MEMORY;
    if (maxval <= 255U) {
        uint8_t* raw = (uint8_t*)malloc(nsamples);
        if (!raw) { fclose(fp); return RM_ERR_MEMORY; }
        size_t got = fread(raw, 1, nsamples, fp);
        fclose(fp);
        if (got != nsamples) { free(raw); return RM_ERR_IO; }
        st = rm_image_from_u8(out, raw, w, h, (uint32_t)ch);
        free(raw);
    } else {
        size_t nbytes = nsamples * 2U;
        uint8_t* raw = (uint8_t*)malloc(nbytes);
        uint16_t* u16 = (uint16_t*)malloc(nsamples * sizeof(uint16_t));
        if (!raw || !u16) { free(raw); free(u16); fclose(fp); return RM_ERR_MEMORY; }
        size_t got = fread(raw, 1, nbytes, fp);
        fclose(fp);
        if (got != nbytes) { free(raw); free(u16); return RM_ERR_IO; }
        for (size_t i = 0; i < nsamples; ++i) {
            uint32_t v = ((uint32_t)raw[i * 2] << 8) | raw[i * 2 + 1];
            if (maxval != 65535U) v = (v * 65535U + maxval / 2U) / maxval;
            u16[i] = (uint16_t)v;
        }
        st = rm_image_from_u16(out, u16, w, h, (uint32_t)ch);
        free(raw);
        free(u16);
    }
    return st;
}

static RM_Status save_pnm(const RM_Image* img, const char* path, uint32_t depth, bool gray) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return RM_ERR_IO;
    uint32_t ch = gray ? 1U : 3U;
    uint32_t maxval = (depth == 16) ? 65535U : 255U;
    fprintf(fp, "%s\n%u %u\n%u\n", gray ? "P5" : "P6", img->w, img->h, maxval);

    size_t nsamples = (size_t)img->w * img->h * ch;
    RM_Status st = RM_OK;
    if (depth == 16) {
        uint16_t* u16 = (uint16_t*)malloc(nsamples * sizeof(uint16_t));
        uint8_t* be   = (uint8_t*)malloc(nsamples * 2U);
        if (!u16 || !be) { free(u16); free(be); fclose(fp); return RM_ERR_MEMORY; }
        st = rm_image_to_u16(img, u16, ch);
        if (st == RM_OK) {
            for (size_t i = 0; i < nsamples; ++i) {
                be[i * 2]     = (uint8_t)(u16[i] >> 8);
                be[i * 2 + 1] = (uint8_t)(u16[i] & 0xFFU);
            }
            if (fwrite(be, 1, nsamples * 2U, fp) != nsamples * 2U) st = RM_ERR_IO;
        }
        free(u16); free(be);
    } else {
        uint8_t* u8 = (uint8_t*)malloc(nsamples);
        if (!u8) { fclose(fp); return RM_ERR_MEMORY; }
        st = rm_image_to_u8(img, u8, ch);
        if (st == RM_OK && fwrite(u8, 1, nsamples, fp) != nsamples) st = RM_ERR_IO;
        free(u8);
    }
    fclose(fp);
    return st;
}

/* ------------------------------------------------------------------------- */
/* Optional Delegate Implementations                                         */
/* ------------------------------------------------------------------------- */

#ifdef RM_WITH_LIBPNG
static RM_Status load_png_delegate(const char* path, RM_Image* out) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return RM_ERR_IO;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { fclose(fp); return RM_ERR_MEMORY; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); fclose(fp); return RM_ERR_MEMORY; }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        fclose(fp);
        return RM_ERR_FORMAT;
    }
    png_init_io(png, fp);
    png_read_info(png, info);

    uint32_t w = png_get_image_width(png, info);
    uint32_t h = png_get_image_height(png, info);
    int ctype  = png_get_color_type(png, info);
    int bdepth = png_get_bit_depth(png, info);

    if (ctype == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (ctype == PNG_COLOR_TYPE_GRAY && bdepth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (bdepth == 16) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        png_set_swap(png);
#endif
    }
    png_read_update_info(png, info);
    uint32_t ch = png_get_channels(png, info);
    size_t rowbytes = png_get_rowbytes(png, info);
    uint8_t* raw = (uint8_t*)malloc(rowbytes * h);
    png_bytep* rows = (png_bytep*)malloc(sizeof(png_bytep) * h);
    if (!raw || !rows) {
        free(raw); free(rows);
        png_destroy_read_struct(&png, &info, nullptr);
        fclose(fp);
        return RM_ERR_MEMORY;
    }
    for (uint32_t y = 0; y < h; ++y) rows[y] = raw + (size_t)y * rowbytes;
    png_read_image(png, rows);
    png_destroy_read_struct(&png, &info, nullptr);
    fclose(fp);
    free(rows);

    RM_Status st = (bdepth == 16)
        ? rm_image_from_u16(out, (const uint16_t*)raw, w, h, ch)
        : rm_image_from_u8(out, raw, w, h, ch);
    free(raw);
    return st;
}

static RM_Status save_png_delegate(const RM_Image* img, const char* path, uint32_t depth) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return RM_ERR_IO;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { fclose(fp); return RM_ERR_MEMORY; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_write_struct(&png, nullptr); fclose(fp); return RM_ERR_MEMORY; }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        return RM_ERR_IO;
    }
    png_init_io(png, fp);
    uint32_t ch = (img->channels == 1) ? 1U : ((img->channels == 4) ? 4U : 3U);
    int ctype = (ch == 1) ? PNG_COLOR_TYPE_GRAY : ((ch == 4) ? PNG_COLOR_TYPE_RGB_ALPHA : PNG_COLOR_TYPE_RGB);
    int bd = (depth == 16) ? 16 : 8;
    png_set_IHDR(png, info, img->w, img->h, bd, ctype, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_set_compression_level(png, 3);
    png_write_info(png, info);

    size_t nsamples = (size_t)img->w * img->h * ch;
    RM_Status st = RM_OK;
    if (bd == 16) {
        uint16_t* u16 = (uint16_t*)malloc(nsamples * sizeof(uint16_t));
        if (!u16) { png_destroy_write_struct(&png, &info); fclose(fp); return RM_ERR_MEMORY; }
        st = rm_image_to_u16(img, u16, ch);
        if (st == RM_OK) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            png_set_swap(png);
#endif
            for (uint32_t y = 0; y < img->h; ++y) {
                png_write_row(png, (png_bytep)(u16 + (size_t)y * img->w * ch));
            }
        }
        free(u16);
    } else {
        uint8_t* u8 = (uint8_t*)malloc(nsamples);
        if (!u8) { png_destroy_write_struct(&png, &info); fclose(fp); return RM_ERR_MEMORY; }
        st = rm_image_to_u8(img, u8, ch);
        if (st == RM_OK) {
            for (uint32_t y = 0; y < img->h; ++y) {
                png_write_row(png, (png_bytep)(u8 + (size_t)y * img->w * ch));
            }
        }
        free(u8);
    }
    png_write_end(png, info);
    png_destroy_write_struct(&png, &info);
    fclose(fp);
    return st;
}
#endif

#ifdef RM_WITH_LIBJPEG
struct rm_jpeg_err {
    struct jpeg_error_mgr pub;
    jmp_buf jbuf;
};
static void rm_jpeg_error_exit(j_common_ptr cinfo) {
    struct rm_jpeg_err* err = (struct rm_jpeg_err*)cinfo->err;
    longjmp(err->jbuf, 1);
}

static RM_Status load_jpeg_delegate(const char* path, RM_Image* out) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return RM_ERR_IO;
    struct jpeg_decompress_struct cinfo;
    struct rm_jpeg_err jerr;
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = rm_jpeg_error_exit;
    uint8_t* raw = nullptr;
    if (setjmp(jerr.jbuf)) {
        free(raw);
        jpeg_destroy_decompress(&cinfo);
        fclose(fp);
        return RM_ERR_FORMAT;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, fp);
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = (cinfo.num_components == 1) ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_start_decompress(&cinfo);
    uint32_t w = cinfo.output_width, h = cinfo.output_height, ch = (uint32_t)cinfo.output_components;
    size_t rowbytes = (size_t)w * ch;
    raw = (uint8_t*)malloc(rowbytes * h);
    if (!raw) { jpeg_destroy_decompress(&cinfo); fclose(fp); return RM_ERR_MEMORY; }
    while (cinfo.output_scanline < h) {
        JSAMPROW row = raw + (size_t)cinfo.output_scanline * rowbytes;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    fclose(fp);
    RM_Status st = rm_image_from_u8(out, raw, w, h, ch);
    free(raw);
    return st;
}

static RM_Status save_jpeg_delegate(const RM_Image* img, const char* path, int quality) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return RM_ERR_IO;
    uint32_t ch = (img->channels == 1) ? 1U : 3U;
    size_t nbytes = (size_t)img->w * img->h * ch;
    uint8_t* raw = (uint8_t*)malloc(nbytes);
    if (!raw) { fclose(fp); return RM_ERR_MEMORY; }
    RM_Status st = rm_image_to_u8(img, raw, ch);
    if (st != RM_OK) { free(raw); fclose(fp); return st; }

    struct jpeg_compress_struct cinfo;
    struct rm_jpeg_err jerr;
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = rm_jpeg_error_exit;
    if (setjmp(jerr.jbuf)) {
        free(raw);
        jpeg_destroy_compress(&cinfo);
        fclose(fp);
        return RM_ERR_DELEGATE;
    }
    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);
    cinfo.image_width      = img->w;
    cinfo.image_height     = img->h;
    cinfo.input_components = (int)ch;
    cinfo.in_color_space   = (ch == 1) ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality < 1 ? 1 : (quality > 100 ? 100 : quality), TRUE);
    jpeg_start_compress(&cinfo, TRUE);
    size_t rowbytes = (size_t)img->w * ch;
    while (cinfo.next_scanline < img->h) {
        JSAMPROW row = raw + (size_t)cinfo.next_scanline * rowbytes;
        jpeg_write_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    fclose(fp);
    free(raw);
    return RM_OK;
}
#endif

#ifdef RM_WITH_LIBTIFF
static RM_Status load_tiff_delegate(const char* path, RM_Image* out) {
    TIFF* tif = TIFFOpen(path, "r");
    if (!tif) return RM_ERR_IO;
    uint32_t w = 0, h = 0;
    uint16_t bps = 8, spp = 1;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    if (w == 0 || h == 0 || (bps != 8 && bps != 16) || (spp < 1 || spp > 4)) {
        TIFFClose(tif);
        return RM_ERR_UNSUPPORTED;
    }
    size_t scan_sz = (size_t)TIFFScanlineSize(tif);
    uint8_t* raw = (uint8_t*)malloc(scan_sz * h);
    if (!raw) { TIFFClose(tif); return RM_ERR_MEMORY; }
    for (uint32_t y = 0; y < h; ++y) {
        if (TIFFReadScanline(tif, raw + (size_t)y * scan_sz, y, 0) < 0) {
            free(raw); TIFFClose(tif); return RM_ERR_IO;
        }
    }
    TIFFClose(tif);
    RM_Status st = (bps == 16)
        ? rm_image_from_u16(out, (const uint16_t*)raw, w, h, spp)
        : rm_image_from_u8(out, raw, w, h, spp);
    free(raw);
    return st;
}

static RM_Status save_tiff_delegate(const RM_Image* img, const char* path, uint32_t depth) {
    TIFF* tif = TIFFOpen(path, "w");
    if (!tif) return RM_ERR_IO;
    uint16_t spp = (uint16_t)((img->channels == 1) ? 1 : ((img->channels == 4) ? 4 : 3));
    uint16_t bps = (uint16_t)((depth == 16) ? 16 : 8);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, img->w);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, img->h);
    /* IMPORTANT: PHOTOMETRIC must be set before SAMPLESPERPIXEL in libtiff */
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, (spp == 1) ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, spp);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, bps);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
    if (spp == 4) {
        uint16_t extra = EXTRASAMPLE_UNASSALPHA;
        TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, 1, &extra);
    }

    size_t nsamples = (size_t)img->w * img->h * spp;
    RM_Status st = RM_OK;
    if (bps == 16) {
        uint16_t* u16 = (uint16_t*)malloc(nsamples * sizeof(uint16_t));
        if (!u16) { TIFFClose(tif); return RM_ERR_MEMORY; }
        st = rm_image_to_u16(img, u16, spp);
        if (st == RM_OK) {
            for (uint32_t y = 0; y < img->h; ++y) {
                if (TIFFWriteScanline(tif, u16 + (size_t)y * img->w * spp, y, 0) < 0) {
                    st = RM_ERR_IO; break;
                }
            }
        }
        free(u16);
    } else {
        uint8_t* u8 = (uint8_t*)malloc(nsamples);
        if (!u8) { TIFFClose(tif); return RM_ERR_MEMORY; }
        st = rm_image_to_u8(img, u8, spp);
        if (st == RM_OK) {
            for (uint32_t y = 0; y < img->h; ++y) {
                if (TIFFWriteScanline(tif, u8 + (size_t)y * img->w * spp, y, 0) < 0) {
                    st = RM_ERR_IO; break;
                }
            }
        }
        free(u8);
    }
    TIFFClose(tif);
    return st;
}
#endif

#ifdef RM_WITH_LIBWEBP
static RM_Status load_webp_delegate(const char* path, RM_Image* out) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return RM_ERR_IO;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return RM_ERR_FORMAT; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(fp); return RM_ERR_MEMORY; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return RM_ERR_IO; }
    fclose(fp);
    int w = 0, h = 0;
    uint8_t* rgba = WebPDecodeRGBA(buf, (size_t)sz, &w, &h);
    free(buf);
    if (!rgba || w <= 0 || h <= 0) { if (rgba) WebPFree(rgba); return RM_ERR_FORMAT; }
    RM_Status st = rm_image_from_u8(out, rgba, (uint32_t)w, (uint32_t)h, 4);
    WebPFree(rgba);
    return st;
}

static RM_Status save_webp_delegate(const RM_Image* img, const char* path, int quality) {
    size_t n = (size_t)img->w * img->h * 4U;
    uint8_t* rgba = (uint8_t*)malloc(n);
    if (!rgba) return RM_ERR_MEMORY;
    RM_Status st = rm_image_to_u8(img, rgba, 4);
    if (st != RM_OK) { free(rgba); return st; }
    uint8_t* out_buf = nullptr;
    size_t out_sz = (quality >= 100)
        ? WebPEncodeLosslessRGBA(rgba, (int)img->w, (int)img->h, (int)img->w * 4, &out_buf)
        : WebPEncodeRGBA(rgba, (int)img->w, (int)img->h, (int)img->w * 4,
                         (float)(quality < 1 ? 1 : quality), &out_buf);
    free(rgba);
    if (out_sz == 0 || !out_buf) { if (out_buf) WebPFree(out_buf); return RM_ERR_IO; }
    FILE* fp = fopen(path, "wb");
    if (!fp) { WebPFree(out_buf); return RM_ERR_IO; }
    if (fwrite(out_buf, 1, out_sz, fp) != out_sz) st = RM_ERR_IO;
    fclose(fp);
    WebPFree(out_buf);
    return st;
}
#endif

/* ------------------------------------------------------------------------- */
/* RCRE Built-in Codec Helpers (Zero-Dependency)                             */
/* ------------------------------------------------------------------------- */

static RM_Status load_via_rcre_tensor(const char* path, RM_Image* out, int fmt) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return RM_ERR_IO;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fclose(fp);
    if (sz <= 0) return RM_ERR_FORMAT;

    /* Reserve generous arena for decoded U8 image */
    size_t cap = (size_t)sz * 8U + 64U * 1024U * 1024U;
    if (cap > 512U * 1024U * 1024U) cap = 512U * 1024U * 1024U;
    uint8_t* mem = (uint8_t*)malloc(cap);
    if (!mem) return RM_ERR_MEMORY;
    RCRE_Arena arena;
    if (rcre_arena_from_buffer(&arena, mem, cap) != RCRE_OK) { free(mem); return RM_ERR_MEMORY; }

    RCRE_Tensor t;
    memset(&t, 0, sizeof(t));
    int rc = -1;
    if (fmt == 0)      rc = rcre_codec_load_bmp(path, &arena, &t);
    else if (fmt == 1) rc = rcre_codec_load_png(path, &arena, &t);
    else               rc = rcre_codec_load_jpeg(path, &arena, &t);
    if (rc != RCRE_OK || !t.data || t.ndim < 2) {
        free(mem);
        return RM_ERR_FORMAT;
    }
    uint32_t h = (uint32_t)t.shape[0];
    uint32_t w = (uint32_t)t.shape[1];
    uint32_t ch = (t.ndim >= 3) ? (uint32_t)t.shape[2] : 1U;
    RM_Status st = rm_image_from_u8(out, (const uint8_t*)t.data, w, h, ch);
    free(mem);
    return st;
}

static RM_Status save_via_rcre_tensor(const RM_Image* img, const char* path, int fmt, int quality) {
    uint32_t ch = (fmt == 2) ? 3U : ((img->channels == 4) ? 4U : ((img->channels == 1) ? 1U : 3U));
    if (fmt == 0) ch = 3U; /* BMP 24-bit */
    size_t n = (size_t)img->w * img->h * ch;
    uint8_t* u8 = (uint8_t*)malloc(n);
    if (!u8) return RM_ERR_MEMORY;
    RM_Status st = rm_image_to_u8(img, u8, ch);
    if (st != RM_OK) { free(u8); return st; }

    RCRE_Tensor t;
    memset(&t, 0, sizeof(t));
    t.data       = u8;
    t.dtype      = RCRE_DTYPE_U8;
    t.layout     = RCRE_LAYOUT_HWC;
    t.ndim       = 3;
    t.shape[0]   = img->h;
    t.shape[1]   = img->w;
    t.shape[2]   = ch;
    t.strides[2] = 1;
    t.strides[1] = (int64_t)ch;
    t.strides[0] = (int64_t)img->w * (int64_t)ch;
    t.numel      = n;
    t.is_view    = true;

    int rc = -1;
    if (fmt == 0)      rc = rcre_codec_save_bmp(&t, path);
    else if (fmt == 1) rc = rcre_codec_save_png(&t, path);
    else               rc = rcre_codec_save_jpeg(&t, path, quality);
    free(u8);
    return (rc == RCRE_OK) ? RM_OK : RM_ERR_IO;
}

/* ------------------------------------------------------------------------- */
/* Public Read / Write API                                                   */
/* ------------------------------------------------------------------------- */

RM_Status rm_read_image(const char* path, RM_Image* out) {
    if (!path || !out) return RM_ERR_ARG;
    FILE* fp = fopen(path, "rb");
    if (!fp) return RM_ERR_IO;
    uint8_t magic[12] = {0};
    size_t n = fread(magic, 1, sizeof(magic), fp);
    fclose(fp);
    if (n < 2) return RM_ERR_FORMAT;

    /* PNM (P5/P6) */
    if (magic[0] == 'P' && (magic[1] == '5' || magic[1] == '6')) {
        return load_pnm(path, out);
    }
    /* PNG */
    if (n >= 8 && magic[0] == 0x89 && magic[1] == 'P' && magic[2] == 'N' && magic[3] == 'G') {
#ifdef RM_WITH_LIBPNG
        return load_png_delegate(path, out);
#else
        return load_via_rcre_tensor(path, out, 1);
#endif
    }
    /* JPEG */
    if (magic[0] == 0xFF && magic[1] == 0xD8) {
#ifdef RM_WITH_LIBJPEG
        return load_jpeg_delegate(path, out);
#else
        return load_via_rcre_tensor(path, out, 2);
#endif
    }
    /* BMP */
    if (magic[0] == 'B' && magic[1] == 'M') {
        return load_via_rcre_tensor(path, out, 0);
    }
    /* TIFF */
    if (n >= 4 && ((magic[0] == 'I' && magic[1] == 'I' && magic[2] == 42 && magic[3] == 0) ||
                   (magic[0] == 'M' && magic[1] == 'M' && magic[2] == 0 && magic[3] == 42))) {
#ifdef RM_WITH_LIBTIFF
        return load_tiff_delegate(path, out);
#else
        return RM_ERR_DELEGATE;
#endif
    }
    /* WebP */
    if (n >= 12 && memcmp(magic, "RIFF", 4) == 0 && memcmp(magic + 8, "WEBP", 4) == 0) {
#ifdef RM_WITH_LIBWEBP
        return load_webp_delegate(path, out);
#else
        return RM_ERR_DELEGATE;
#endif
    }
    return RM_ERR_FORMAT;
}

RM_Status rm_write_image(const RM_Image* img, const char* path, int quality, uint32_t bit_depth) {
    if (!img || !img->data || !path) return RM_ERR_ARG;
    /* Explicit codec-free sink (matches GM null:) */
    if (strcmp(path, "null:") == 0) return RM_OK;
    if (quality <= 0) quality = 90;
    if (bit_depth != 8 && bit_depth != 16) bit_depth = img->bit_depth ? img->bit_depth : 8;

    if (has_ext_ci(path, ".pgm")) return save_pnm(img, path, bit_depth, true);
    if (has_ext_ci(path, ".ppm") || has_ext_ci(path, ".pnm")) return save_pnm(img, path, bit_depth, false);
    if (has_ext_ci(path, ".bmp")) return save_via_rcre_tensor(img, path, 0, quality);
    if (has_ext_ci(path, ".png")) {
#ifdef RM_WITH_LIBPNG
        return save_png_delegate(img, path, bit_depth);
#else
        return save_via_rcre_tensor(img, path, 1, quality);
#endif
    }
    if (has_ext_ci(path, ".jpg") || has_ext_ci(path, ".jpeg")) {
#ifdef RM_WITH_LIBJPEG
        RM_Status st = save_jpeg_delegate(img, path, quality);
        if (st == RM_OK) return RM_OK;
        /* Graceful fallback if system libjpeg-turbo hits a runtime write quirk */
        return save_via_rcre_tensor(img, path, 2, quality);
#else
        return save_via_rcre_tensor(img, path, 2, quality);
#endif
    }
    if (has_ext_ci(path, ".tif") || has_ext_ci(path, ".tiff")) {
#ifdef RM_WITH_LIBTIFF
        return save_tiff_delegate(img, path, bit_depth);
#else
        return RM_ERR_DELEGATE;
#endif
    }
    if (has_ext_ci(path, ".webp")) {
#ifdef RM_WITH_LIBWEBP
        return save_webp_delegate(img, path, quality);
#else
        return RM_ERR_DELEGATE;
#endif
    }
    return RM_ERR_UNSUPPORTED;
}

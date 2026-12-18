/**
 * @file rm_cli.c
 * @brief Turnkey GraphicsMagick-flavored CLI for RCRE-Magick.
 *
 * Subcommands:
 *   convert <in> [ops...] <out>   — full operator pipeline (--stream / --eager / --profile)
 *   info <in>                     — geometry, channels, bit depth, EXIF, SIMD & delegates
 *   qr <text> <out>               — ISO/IEC 18004 QR code generator
 *   display <in>                  — Kitty / Sixel / ANSI half-block terminal preview
 *   montage <in...> <out>         — tiled grid layout with gap & background
 *   bench [--size 4k|1080p] [-jN] — honest in-process kernel + streaming-vs-eager bench
 */

#include "rcre_magick.h"
#include "rcre_prof.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double cli_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void print_version(void) {
    printf("rcre-magick %s (RCRE v%d.%d.%d, SIMD: %s, Codecs: %s, ISO C23)\n",
           RM_VERSION_STR, RCRE_VERSION_MAJOR, RCRE_VERSION_MINOR, RCRE_VERSION_PATCH,
           rm_simd_backend_name(), rm_delegates_info());
}

static void print_help(void) {
    print_version();
    printf(
        "\nUsage:\n"
        "  rcre-magick convert <in> [ops...] <out>\n"
        "  rcre-magick info <in>\n"
        "  rcre-magick qr <text> <out> [--level L|M|Q|H] [--scale N] [--qz N]\n"
        "  rcre-magick display <in> [--proto auto|kitty|sixel|ansi] [--width N]\n"
        "  rcre-magick montage <in1> <in2> ... [-tile CxR] [-geometry WxH+GAP] <out>\n"
        "  rcre-magick bench [--size 4k|1080p] [-j N]\n\n"
        "Convert operators (applied in order):\n"
        "  -filter <name>          point|box|triangle|hermite|hanning|hamming|blackman|\n"
        "                          gaussian|quadratic|cubic|catrom|mitchell|lanczos|bessel|sinc\n"
        "  -resize <WxH|PCT%%[:f]>  GM-exact 16-filter continuous resampling\n"
        "  -blur <sigma>           True separable H->V Gaussian blur (no RotateImage)\n"
        "  -sharpen <sigma>        Unsharp sharpening (sigma, amount=1.0)\n"
        "  -unsharp <s,amt,thr>    Unsharp mask\n"
        "  -convolve <c0,c1,...>   Odd KxK convolution (3x3 uses SIMD sliding window)\n"
        "  -modulate <b,s,h>       GM-exact HSL modulate (percents, 100=identity)\n"
        "  -gamma <g>              Gamma curve\n"
        "  -level <b,w[,g]>        Black/white point stretch in [0,1] + optional gamma\n"
        "  -contrast <amt>         Contrast around midpoint 0.5\n"
        "  -negate                 Invert RGB channels\n"
        "  -threshold <0..1|pct%%>  Binary luma threshold\n"
        "  -colorspace <cs>        gray|srgb|linear|hsv\n"
        "  -gray2rgb               Promote 1-channel gray to 3-channel RGB\n"
        "  -erode|-dilate|-open|-close <r>   Separable O(r) morphology\n"
        "  -dither <levels>        Serpentine Floyd-Steinberg dithering\n"
        "  -palette|-colors <k>[,T[,seed]]   RCRE e-means optimal palette quantization\n"
        "  -crop <WxH+X+Y>         Region crop\n"
        "  -flip | -flop           Vertical / horizontal mirror\n"
        "  -rotate <deg>           Exact 90/180/270 or arbitrary bilinear rotation\n"
        "  -trim [tol]             Trim uniform border\n"
        "  -border <px>            Add border frame\n"
        "  -extent <WxH>           Center image on canvas\n"
        "  -caption <text>         Paint 5x7 bitmap caption overlay\n"
        "  -quality <1..100>       JPEG/WebP encode quality (default 90)\n"
        "  -depth <8|16>           Output bit depth hint (PNM/PNG/TIFF)\n"
        "  -j <threads>            ThreadPool worker count (0=auto)\n"
        "  --stream | --eager      Pipeline mode (default: --stream)\n"
        "  --profile <trace.json>  Export RCRE Perfetto/Chrome trace JSON\n"
    );
}

static bool parse_resize_spec(const char* spec, uint32_t cur_w, uint32_t cur_h,
                              uint32_t* out_w, uint32_t* out_h, RM_Filter* out_f, bool* has_f) {
    char buf[128];
    strncpy(buf, spec, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    *has_f = false;
    char* colon = strchr(buf, ':');
    if (colon) {
        *colon = '\0';
        *out_f = rm_filter_from_name(colon + 1);
        *has_f = true;
    }
    char* pct = strchr(buf, '%');
    if (pct) {
        *pct = '\0';
        double p = atof(buf);
        if (!(p > 0.0)) return false;
        uint32_t nw = (uint32_t)floor((double)cur_w * p * 0.01 + 0.5);
        uint32_t nh = (uint32_t)floor((double)cur_h * p * 0.01 + 0.5);
        *out_w = nw ? nw : 1;
        *out_h = nh ? nh : 1;
        return true;
    }
    char* x = strchr(buf, 'x');
    if (!x) x = strchr(buf, 'X');
    if (x) {
        *x = '\0';
        uint32_t nw = (uint32_t)strtoul(buf, nullptr, 10);
        uint32_t nh = (uint32_t)strtoul(x + 1, nullptr, 10);
        if (nw == 0 && nh == 0) return false;
        if (nw == 0) nw = (uint32_t)floor((double)cur_w * ((double)nh / (double)cur_h) + 0.5);
        if (nh == 0) nh = (uint32_t)floor((double)cur_h * ((double)nw / (double)cur_w) + 0.5);
        *out_w = nw ? nw : 1;
        *out_h = nh ? nh : 1;
        return true;
    }
    return false;
}

static bool parse_csv_floats(const char* s, float* out, int max_n, int* got) {
    *got = 0;
    const char* p = s;
    while (*p && *got < max_n) {
        char* end = nullptr;
        float v = strtof(p, &end);
        if (end == p) return false;
        out[(*got)++] = v;
        p = end;
        if (*p == ',') p++;
        else if (*p == '\0') break;
    }
    return *got > 0;
}

static int cmd_info(int argc, char** argv) {
    if (argc < 1) { fprintf(stderr, "Usage: rcre-magick info <in>\n"); return 1; }
    const char* path = argv[0];
    RM_Image img;
    RM_Status st = rm_read_image(path, &img);
    if (st != RM_OK) {
        fprintf(stderr, "Error reading '%s': %s\n", path, rm_strerror(st));
        return 1;
    }
    const char* cs = (img.colorspace == RM_CS_GRAY) ? "GRAY"
                   : (img.colorspace == RM_CS_LINEAR ? "LINEAR"
                   : (img.colorspace == RM_CS_HSV ? "HSV" : "sRGB"));
    printf("File:       %s\n", path);
    printf("Geometry:   %ux%u (%.2f MP)\n", img.w, img.h, (double)img.w * img.h / 1e6);
    printf("Channels:   %u (internal RGBA F32, %zu bytes)\n",
           img.channels, (size_t)img.w * img.h * 16U);
    printf("Bit depth:  %u-bit source\n", img.bit_depth);
    printf("Colorspace: %s\n", cs);
    printf("SIMD:       %s\n", rm_simd_backend_name());
    printf("Codecs:     %s\n", rm_delegates_info());

    RM_ExifInfo exif;
    if (rm_exif_read_file(path, &exif) == RM_OK) {
        char ebuf[1024];
        rm_exif_format(&exif, ebuf, sizeof(ebuf));
        printf("%s", ebuf);
        rm_exif_free(&exif);
    }
    rm_image_destroy(&img);
    return 0;
}

static int cmd_qr(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: rcre-magick qr <text> <out> [--level L|M|Q|H] [--scale N] [--qz N]\n");
        return 1;
    }
    const char* text = argv[0];
    const char* out_path = argv[1];
    RM_QREcc ecc = RM_QR_M;
    uint32_t scale = 6, qz = 4;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--level") == 0 && i + 1 < argc) {
            char c = (char)toupper((unsigned char)argv[++i][0]);
            ecc = (c == 'L') ? RM_QR_L : ((c == 'Q') ? RM_QR_Q : ((c == 'H') ? RM_QR_H : RM_QR_M));
        } else if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc) {
            scale = (uint32_t)strtoul(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--qz") == 0 && i + 1 < argc) {
            qz = (uint32_t)strtoul(argv[++i], nullptr, 10);
        }
    }
    RM_Image qr;
    RM_Status st = rm_qr_encode(text, strlen(text), ecc, scale, qz, &qr);
    if (st != RM_OK) { fprintf(stderr, "QR encode failed: %s\n", rm_strerror(st)); return 1; }
    uint32_t qw = qr.w, qh = qr.h;
    st = rm_write_image(&qr, out_path, 95, 8);
    rm_image_destroy(&qr);
    if (st != RM_OK) { fprintf(stderr, "Write failed: %s\n", rm_strerror(st)); return 1; }
    printf("QR code written to %s (%ux%u)\n", out_path, qw, qh);
    return 0;
}

static int cmd_display(int argc, char** argv) {
    if (argc < 1) {
        fprintf(stderr, "Usage: rcre-magick display <in> [--proto auto|kitty|sixel|ansi] [--width N]\n");
        return 1;
    }
    const char* path = argv[0];
    RM_DisplayProto proto = RM_DISP_AUTO;
    uint32_t width = 64;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--proto") == 0 && i + 1 < argc) {
            const char* p = argv[++i];
            if (strcmp(p, "kitty") == 0) proto = RM_DISP_KITTY;
            else if (strcmp(p, "sixel") == 0) proto = RM_DISP_SIXEL;
            else if (strcmp(p, "ansi") == 0) proto = RM_DISP_ANSI;
            else proto = RM_DISP_AUTO;
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            width = (uint32_t)strtoul(argv[++i], nullptr, 10);
        }
    }
    RM_Image img;
    RM_Status st = rm_read_image(path, &img);
    if (st != RM_OK) { fprintf(stderr, "Error reading '%s': %s\n", path, rm_strerror(st)); return 1; }
    st = rm_display_terminal(&img, proto, width);
    rm_image_destroy(&img);
    return (st == RM_OK) ? 0 : 1;
}

static int cmd_montage(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: rcre-magick montage <in1> ... [-tile CxR] [-geometry WxH+GAP] <out>\n");
        return 1;
    }
    const char* inputs[128];
    size_t n_in = 0;
    uint32_t cols = 0, tw = 256, th = 256, gap = 8;
    for (int i = 0; i < argc - 1; ++i) {
        if (strcmp(argv[i], "-tile") == 0 && i + 1 < argc - 1) {
            cols = (uint32_t)strtoul(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "-geometry") == 0 && i + 1 < argc - 1) {
            const char* g = argv[++i];
            unsigned uw = tw, uh = th, ug = gap;
            if (sscanf(g, "%ux%u+%u", &uw, &uh, &ug) >= 2) { tw = uw; th = uh; gap = ug; }
        } else if (n_in < 128) {
            inputs[n_in++] = argv[i];
        }
    }
    const char* out_path = argv[argc - 1];
    if (n_in == 0) { fprintf(stderr, "No input images provided.\n"); return 1; }
    RM_Image* imgs = (RM_Image*)calloc(n_in, sizeof(RM_Image));
    if (!imgs) return 1;
    for (size_t i = 0; i < n_in; ++i) {
        RM_Status st = rm_read_image(inputs[i], &imgs[i]);
        if (st != RM_OK) {
            fprintf(stderr, "Error reading '%s': %s\n", inputs[i], rm_strerror(st));
            for (size_t j = 0; j < i; ++j) rm_image_destroy(&imgs[j]);
            free(imgs);
            return 1;
        }
    }
    RM_Image out;
    RM_Status st = rm_op_montage(imgs, n_in, &out, cols, tw, th, gap, nullptr, RM_FILTER_LANCZOS, nullptr);
    for (size_t i = 0; i < n_in; ++i) rm_image_destroy(&imgs[i]);
    free(imgs);
    if (st != RM_OK) { fprintf(stderr, "Montage failed: %s\n", rm_strerror(st)); return 1; }
    uint32_t ow = out.w, oh = out.h;
    st = rm_write_image(&out, out_path, 90, 8);
    rm_image_destroy(&out);
    if (st != RM_OK) { fprintf(stderr, "Write failed: %s\n", rm_strerror(st)); return 1; }
    printf("Montage written to %s (%ux%u, %zu tiles)\n", out_path, ow, oh, n_in);
    return 0;
}

static int cmd_convert(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: rcre-magick convert <in> [ops...] <out>\n");
        return 1;
    }
    const char* in_path = argv[0];
    const char* out_path = argv[argc - 1];
    bool use_stream = true;
    int threads = 0, quality = 90;
    uint32_t out_depth = 0;
    const char* profile_path = nullptr;
    RM_Filter cur_filter = RM_FILTER_LANCZOS;

    /* First scan global execution flags */
    for (int i = 1; i < argc - 1; ++i) {
        if (strcmp(argv[i], "--eager") == 0) use_stream = false;
        else if (strcmp(argv[i], "--stream") == 0) use_stream = true;
        else if (strcmp(argv[i], "-j") == 0 && i + 1 < argc - 1) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-quality") == 0 && i + 1 < argc - 1) quality = atoi(argv[++i]);
        else if (strcmp(argv[i], "-depth") == 0 && i + 1 < argc - 1) out_depth = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc - 1) profile_path = argv[++i];
    }

    RCRE_ProfContext* prof = profile_path ? rcre_prof_init(64) : nullptr;

    RCRE_ThreadPool* pool = rcre_threadpool_create((size_t)(threads < 0 ? 0 : threads));

    double t_read0 = cli_now_ms();
    RM_Image src;
    RM_Status st = rm_read_image(in_path, &src);
    if (st != RM_OK) {
        fprintf(stderr, "Error reading '%s': %s\n", in_path, rm_strerror(st));
        if (pool) rcre_threadpool_destroy(pool);
        return 1;
    }
    if (out_depth == 0) out_depth = src.bit_depth;
    double t_read1 = cli_now_ms();
    (void)t_read0; (void)t_read1;

    RM_Pipeline pipe;
    rm_pipeline_init(&pipe);
    uint32_t cur_w = src.w, cur_h = src.h;
    char caption_text[256] = {0};
    bool has_caption = false;
    double unsharp_s = 0.0, unsharp_a = 1.0;
    float unsharp_t = 0.0f;
    bool has_unsharp = false;

    for (int i = 1; i < argc - 1; ++i) {
        const char* op = argv[i];
        if (strcmp(op, "--eager") == 0 || strcmp(op, "--stream") == 0) continue;
        if ((strcmp(op, "-j") == 0 || strcmp(op, "-quality") == 0 ||
             strcmp(op, "-depth") == 0 || strcmp(op, "--profile") == 0) && i + 1 < argc - 1) {
            ++i; continue;
        }
        if (strcmp(op, "-filter") == 0 && i + 1 < argc - 1) {
            cur_filter = rm_filter_from_name(argv[++i]);
        } else if (strcmp(op, "-resize") == 0 && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_RESIZE };
            bool has_f = false;
            RM_Filter rf = cur_filter;
            if (!parse_resize_spec(argv[++i], cur_w, cur_h, &s.p.resize.w, &s.p.resize.h, &rf, &has_f)) {
                fprintf(stderr, "Invalid -resize spec: %s\n", argv[i]); goto fail;
            }
            s.p.resize.filter = has_f ? rf : cur_filter;
            cur_w = s.p.resize.w; cur_h = s.p.resize.h;
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-blur") == 0 && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_BLUR };
            s.p.blur.sigma = atof(argv[++i]);
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-sharpen") == 0 && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_SHARPEN };
            s.p.sharpen.sigma = atof(argv[++i]);
            s.p.sharpen.amount = 1.0;
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-unsharp") == 0 && i + 1 < argc - 1) {
            float vals[3] = {1.5f, 1.0f, 0.0f}; int got = 0;
            parse_csv_floats(argv[++i], vals, 3, &got);
            unsharp_s = vals[0]; unsharp_a = vals[1]; unsharp_t = vals[2];
            has_unsharp = true;
        } else if (strcmp(op, "-convolve") == 0 && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_CONVOLVE };
            int got = 0;
            if (!parse_csv_floats(argv[++i], s.p.convolve.k, 49, &got)) goto fail;
            int ks = (int)floor(sqrt((double)got) + 0.5);
            if (ks * ks != got || (ks % 2) == 0) {
                fprintf(stderr, "-convolve requires odd KxK kernel\n"); goto fail;
            }
            s.p.convolve.ksize = ks;
            s.p.convolve.auto_norm = false;
            s.p.convolve.preserve_alpha = true;
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-modulate") == 0 && i + 1 < argc - 1) {
            float vals[3] = {100.0f, 100.0f, 100.0f}; int got = 0;
            parse_csv_floats(argv[++i], vals, 3, &got);
            RM_Stage s = { .type = RM_STAGE_MODULATE };
            s.p.modulate.b = vals[0]; s.p.modulate.s = vals[1]; s.p.modulate.h = vals[2];
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-gamma") == 0 && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_GAMMA };
            s.p.gamma.g = atof(argv[++i]);
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-level") == 0 && i + 1 < argc - 1) {
            float vals[3] = {0.0f, 1.0f, 1.0f}; int got = 0;
            parse_csv_floats(argv[++i], vals, 3, &got);
            RM_Stage s = { .type = RM_STAGE_LEVEL };
            s.p.level.black = vals[0]; s.p.level.white = vals[1]; s.p.level.gamma = vals[2];
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-contrast") == 0 && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_CONTRAST };
            s.p.contrast.amount = strtof(argv[++i], nullptr);
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-negate") == 0) {
            RM_Stage s = { .type = RM_STAGE_NEGATE };
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-threshold") == 0 && i + 1 < argc - 1) {
            const char* tv = argv[++i];
            float t = strtof(tv, nullptr);
            if (strchr(tv, '%')) t *= 0.01f;
            RM_Stage s = { .type = RM_STAGE_THRESHOLD };
            s.p.threshold.thresh = t;
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-colorspace") == 0 && i + 1 < argc - 1) {
            const char* cs = argv[++i];
            RM_Stage s = { .type = RM_STAGE_COLORSPACE };
            if (strcmp(cs, "gray") == 0 || strcmp(cs, "GRAY") == 0) s.p.colorspace.target = RM_CS_GRAY;
            else if (strcmp(cs, "linear") == 0) s.p.colorspace.target = RM_CS_LINEAR;
            else if (strcmp(cs, "hsv") == 0) s.p.colorspace.target = RM_CS_HSV;
            else s.p.colorspace.target = RM_CS_SRGB;
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-gray2rgb") == 0) {
            RM_Stage s = { .type = RM_STAGE_COLORSPACE, .p.colorspace.target = RM_CS_SRGB };
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if ((strcmp(op, "-erode") == 0 || strcmp(op, "-dilate") == 0 ||
                    strcmp(op, "-open") == 0 || strcmp(op, "-close") == 0) && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_MORPHOLOGY };
            s.p.morph.op = (strcmp(op, "-erode") == 0) ? RM_MORPH_ERODE
                         : (strcmp(op, "-dilate") == 0) ? RM_MORPH_DILATE
                         : (strcmp(op, "-open") == 0) ? RM_MORPH_OPEN : RM_MORPH_CLOSE;
            s.p.morph.radius = atoi(argv[++i]);
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-dither") == 0 && i + 1 < argc - 1) {
            RM_Stage s = { .type = RM_STAGE_DITHER };
            s.p.dither.levels = (uint32_t)strtoul(argv[++i], nullptr, 10);
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if ((strcmp(op, "-palette") == 0 || strcmp(op, "-colors") == 0) && i + 1 < argc - 1) {
            float vals[3] = {16.0f, 5.0f, 1234.0f}; int got = 0;
            parse_csv_floats(argv[++i], vals, 3, &got);
            RM_Stage s = { .type = RM_STAGE_PALETTE };
            s.p.palette.k = (uint32_t)vals[0];
            s.p.palette.epochs = vals[1];
            s.p.palette.seed = (uint64_t)vals[2];
            s.p.palette.dither = false;
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-crop") == 0 && i + 1 < argc - 1) {
            unsigned cw = 0, ch = 0, cx = 0, cy = 0;
            if (sscanf(argv[++i], "%ux%u+%u+%u", &cw, &ch, &cx, &cy) < 2) goto fail;
            RM_Stage s = { .type = RM_STAGE_CROP };
            s.p.crop.w = cw; s.p.crop.h = ch; s.p.crop.x = cx; s.p.crop.y = cy;
            cur_w = cw; cur_h = ch;
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-flip") == 0) {
            RM_Stage s = { .type = RM_STAGE_FLIP };
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-flop") == 0) {
            RM_Stage s = { .type = RM_STAGE_FLOP };
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-rotate") == 0 && i + 1 < argc - 1) {
            int deg = atoi(argv[++i]);
            RM_Stage s = { .type = RM_STAGE_ROTATE90, .p.rotate90.degrees = deg };
            if (rm_pipeline_add(&pipe, s) != RM_OK) goto fail;
        } else if (strcmp(op, "-caption") == 0 && i + 1 < argc - 1) {
            strncpy(caption_text, argv[++i], sizeof(caption_text) - 1);
            has_caption = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", op);
            goto fail;
        }
    }

    RM_Image dst;
    RM_PipelineStats pstats;
    if (prof) {
        RCRE_PROFILE_SCOPE(prof, "pipeline", pz_pipe);
        st = use_stream ? rm_pipeline_run_stream(&pipe, &src, &dst, pool, &pstats)
                        : rm_pipeline_run_eager(&pipe, &src, &dst, pool, &pstats);
        RCRE_PROFILE_END(pz_pipe);
    } else {
        st = use_stream ? rm_pipeline_run_stream(&pipe, &src, &dst, pool, &pstats)
                        : rm_pipeline_run_eager(&pipe, &src, &dst, pool, &pstats);
    }
    rm_image_destroy(&src);
    if (st != RM_OK) {
        fprintf(stderr, "Pipeline failed: %s\n", rm_strerror(st));
        if (pool) rcre_threadpool_destroy(pool);
        return 1;
    }

    if (has_unsharp) {
        st = rm_op_unsharp(&dst, &dst, unsharp_s, unsharp_a, unsharp_t, pool);
        if (st != RM_OK) { rm_image_destroy(&dst); if (pool) rcre_threadpool_destroy(pool); return 1; }
    }
    if (has_caption) {
        const float white[4] = {1.0f, 1.0f, 1.0f, 0.95f};
        (void)rm_op_caption(&dst, caption_text, 12, 12, 3, white);
    }

    if (prof) {
        RCRE_PROFILE_SCOPE(prof, "write", pz_write);
        st = rm_write_image(&dst, out_path, quality, out_depth);
        RCRE_PROFILE_END(pz_write);
        (void)rcre_prof_export_perfetto_json(prof, profile_path);
        rcre_prof_free(prof);
    } else {
        st = rm_write_image(&dst, out_path, quality, out_depth);
    }

    if (st != RM_OK) {
        fprintf(stderr, "Error writing '%s': %s\n", out_path, rm_strerror(st));
        rm_image_destroy(&dst);
        if (pool) rcre_threadpool_destroy(pool);
        return 1;
    }

    if (strcmp(out_path, "null:") != 0) {
        printf("[%s] %zu stages -> %s (%ux%u, %.2f ms, scratch %.2f MB vs eager %.2f MB)\n",
               use_stream ? "stream" : "eager", pipe.count, out_path, dst.w, dst.h,
               pstats.elapsed_ms,
               (double)pstats.peak_scratch_bytes / (1024.0 * 1024.0),
               (double)pstats.eager_equiv_bytes / (1024.0 * 1024.0));
    }
    rm_image_destroy(&dst);
    if (pool) rcre_threadpool_destroy(pool);
    return 0;

fail:
    rm_image_destroy(&src);
    if (prof) rcre_prof_free(prof);
    if (pool) rcre_threadpool_destroy(pool);
    return 1;
}

static int cmd_bench(int argc, char** argv) {
    uint32_t w = 3840, h = 2160;
    int threads = 0;
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            const char* sz = argv[++i];
            if (strcmp(sz, "1080p") == 0) { w = 1920; h = 1080; }
            else if (strcmp(sz, "4k") == 0) { w = 3840; h = 2160; }
        } else if (strcmp(argv[i], "-j") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        }
    }

    RCRE_ThreadPool* pool = rcre_threadpool_create((size_t)(threads < 0 ? 0 : threads));
    size_t nw = pool ? rcre_threadpool_worker_count(pool) : 1U;
    double mp = (double)w * h / 1e6;

    printf("RCRE-Magick In-Process Benchmark (%ux%u = %.2f MP, RGBA F32)\n", w, h, mp);
    printf("SIMD Backend: %s | Pool Participants: %zu\n\n", rm_simd_backend_name(), nw);

    RM_Image src, dst;
    if (rm_image_create(&src, w, h, 4, 16) != RM_OK) return 1;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float* p = src.data + ((size_t)y * w + x) * 4U;
            p[0] = (float)x / (float)w;
            p[1] = (float)y / (float)h;
            p[2] = 0.5f + 0.5f * sinf((float)(x ^ y) * 0.01f);
            p[3] = 1.0f;
        }
    }

    const float k3[9] = { 0, -1, 0, -1, 5, -1, 0, -1, 0 };
    printf("%-28s %10s %12s\n", "Operator", "Time (ms)", "MP/s");
    printf("----------------------------------------------------\n");

    /* Warmup + timed 3x3 convolve */
    (void)rm_op_convolve(&src, &dst, k3, 3, false, true, pool); rm_image_destroy(&dst);
    double t0 = cli_now_ms();
    int iters = 5;
    for (int i = 0; i < iters; ++i) {
        (void)rm_op_convolve(&src, &dst, k3, 3, false, true, pool);
        rm_image_destroy(&dst);
    }
    double dt = (cli_now_ms() - t0) / iters;
    printf("%-28s %10.2f %12.1f\n", "convolve 3x3 (SIMD)", dt, mp / (dt * 1e-3));

    /* Separable Gaussian blur sigma=3 */
    (void)rm_op_blur(&src, &dst, 3.0, pool); rm_image_destroy(&dst);
    t0 = cli_now_ms();
    (void)rm_op_blur(&src, &dst, 3.0, pool);
    dt = cli_now_ms() - t0;
    rm_image_destroy(&dst);
    printf("%-28s %10.2f %12.1f\n", "blur sigma=3 (separable)", dt, mp / (dt * 1e-3));

    /* GM-exact resize 50% Triangle & Lanczos (with 1-call warmup each) */
    (void)rm_op_resize(&src, &dst, w / 2, h / 2, RM_FILTER_TRIANGLE, nullptr, pool); rm_image_destroy(&dst);
    t0 = cli_now_ms();
    (void)rm_op_resize(&src, &dst, w / 2, h / 2, RM_FILTER_TRIANGLE, nullptr, pool);
    dt = cli_now_ms() - t0;
    rm_image_destroy(&dst);
    printf("%-28s %10.2f %12.1f\n", "resize 50% (GM triangle)", dt, mp / (dt * 1e-3));

    (void)rm_op_resize(&src, &dst, w / 2, h / 2, RM_FILTER_LANCZOS, nullptr, pool); rm_image_destroy(&dst);
    t0 = cli_now_ms();
    (void)rm_op_resize(&src, &dst, w / 2, h / 2, RM_FILTER_LANCZOS, nullptr, pool);
    dt = cli_now_ms() - t0;
    rm_image_destroy(&dst);
    printf("%-28s %10.2f %12.1f\n", "resize 50% (GM lanczos)", dt, mp / (dt * 1e-3));

    /* GM-exact HSL modulate (with 1-call warmup) */
    (void)rm_op_modulate(&src, &dst, 110.0, 120.0, 105.0, pool); rm_image_destroy(&dst);
    t0 = cli_now_ms();
    (void)rm_op_modulate(&src, &dst, 110.0, 120.0, 105.0, pool);
    dt = cli_now_ms() - t0;
    rm_image_destroy(&dst);
    printf("%-28s %10.2f %12.1f\n", "modulate (GM HSL)", dt, mp / (dt * 1e-3));

    /* 5-stage chained pipeline: Streaming vs Eager */
    RM_Pipeline pipe;
    rm_pipeline_init(&pipe);
    pipe.strip_height = 32;
    RM_Stage s1 = { .type = RM_STAGE_MODULATE, .p.modulate = {108.0, 115.0, 102.0} };
    RM_Stage s2 = { .type = RM_STAGE_CONVOLVE }; memcpy(s2.p.convolve.k, k3, sizeof(k3));
    s2.p.convolve.ksize = 3; s2.p.convolve.preserve_alpha = true;
    RM_Stage s3 = { .type = RM_STAGE_GAMMA, .p.gamma.g = 1.1 };
    RM_Stage s4 = { .type = RM_STAGE_CONTRAST, .p.contrast.amount = 0.15f };
    RM_Stage s5 = { .type = RM_STAGE_CONVOLVE }; memcpy(s5.p.convolve.k, k3, sizeof(k3));
    s5.p.convolve.ksize = 3; s5.p.convolve.preserve_alpha = true;
    (void)rm_pipeline_add(&pipe, s1); (void)rm_pipeline_add(&pipe, s2);
    (void)rm_pipeline_add(&pipe, s3); (void)rm_pipeline_add(&pipe, s4);
    (void)rm_pipeline_add(&pipe, s5);

    RM_PipelineStats ps_stream, ps_eager;
    (void)rm_pipeline_run_stream(&pipe, &src, &dst, pool, &ps_stream);
    rm_image_destroy(&dst);
    (void)rm_pipeline_run_eager(&pipe, &src, &dst, pool, &ps_eager);
    rm_image_destroy(&dst);

    printf("\n5-Stage Pipeline Comparison (modulate -> conv3x3 -> gamma -> contrast -> conv3x3):\n");
    printf("  Eager : %7.2f ms | total intermed = %6.2f MB | peak = %6.2f MB\n",
           ps_eager.elapsed_ms, (double)ps_eager.eager_equiv_bytes / 1048576.0,
           (double)ps_eager.peak_scratch_bytes / 1048576.0);
    printf("  Stream: %7.2f ms | per-worker = %5.2f MB | total (%zuw) = %6.2f MB (%zu strips, %zu fused seg)\n",
           ps_stream.elapsed_ms, (double)ps_stream.peak_scratch_bytes / 1048576.0,
           nw, (double)(ps_stream.peak_scratch_bytes * nw) / 1048576.0,
           ps_stream.strips_processed, ps_stream.fused_segments);

    rm_image_destroy(&src);
    if (pool) rcre_threadpool_destroy(pool);
    return 0;
}

int rm_cli_main(int argc, char** argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        print_help();
        return 0;
    }
    if (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "-v") == 0) {
        print_version();
        return 0;
    }
    const char* cmd = argv[1];
    if (strcmp(cmd, "convert") == 0) return cmd_convert(argc - 2, argv + 2);
    if (strcmp(cmd, "info") == 0)    return cmd_info(argc - 2, argv + 2);
    if (strcmp(cmd, "qr") == 0)      return cmd_qr(argc - 2, argv + 2);
    if (strcmp(cmd, "display") == 0) return cmd_display(argc - 2, argv + 2);
    if (strcmp(cmd, "montage") == 0) return cmd_montage(argc - 2, argv + 2);
    if (strcmp(cmd, "bench") == 0)   return cmd_bench(argc - 2, argv + 2);

    fprintf(stderr, "Unknown subcommand '%s'. Try --help.\n", cmd);
    return 1;
}

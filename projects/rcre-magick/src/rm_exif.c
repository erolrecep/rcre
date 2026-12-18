/**
 * @file rm_exif.c
 * @brief Bounds-checked standalone TIFF (LE/BE) & JPEG APP1 EXIF metadata reader.
 *        Parses IFD0, ExifIFD (0x8769), and GPSIFD (0x8825) directly from raw bytes.
 */

#include "rcre_magick.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t rd16(const uint8_t* b, size_t off, int le, size_t sz) {
    if (off + 2 > sz) return 0;
    return le ? (uint16_t)(b[off] | ((uint16_t)b[off + 1] << 8))
              : (uint16_t)(((uint16_t)b[off] << 8) | b[off + 1]);
}

static uint32_t rd32(const uint8_t* b, size_t off, int le, size_t sz) {
    if (off + 4 > sz) return 0;
    if (le) {
        return (uint32_t)b[off] | ((uint32_t)b[off + 1] << 8) |
               ((uint32_t)b[off + 2] << 16) | ((uint32_t)b[off + 3] << 24);
    }
    return ((uint32_t)b[off] << 24) | ((uint32_t)b[off + 1] << 16) |
           ((uint32_t)b[off + 2] << 8) | (uint32_t)b[off + 3];
}

static size_t tiff_type_size(uint16_t t) {
    switch (t) {
    case 1: case 2: case 6: case 7: return 1;
    case 3: case 8:                 return 2;
    case 4: case 9: case 11:        return 4;
    case 5: case 10:                return 8;
    default:                        return 0;
    }
}

static uint32_t parse_ifd(const uint8_t* b, size_t base, size_t sz, int le,
                          uint32_t off, uint16_t ifd_id, RM_ExifInfo* info) {
    if (base + off + 2 > sz) return 0;
    uint16_t ne = rd16(b, base + off, le, sz);
    if (base + off + 2 + (size_t)ne * 12 > sz) return 0;

    for (uint16_t i = 0; i < ne && info->n_tags < RM_EXIF_MAX_TAGS; ++i) {
        size_t e = base + off + 2 + (size_t)i * 12;
        uint16_t tag   = rd16(b, e, le, sz);
        uint16_t type  = rd16(b, e + 2, le, sz);
        uint32_t count = rd32(b, e + 4, le, sz);
        size_t ts      = tiff_type_size(type);
        if (ts == 0 || count > 65536U) continue;
        size_t total = (size_t)count * ts;
        const uint8_t* val = nullptr;
        if (total <= 4) {
            val = b + e + 8;
        } else {
            uint32_t voff = rd32(b, e + 8, le, sz);
            if (base + voff + total > sz) continue;
            val = b + base + voff;
        }
        RM_ExifTag* t = &info->tags[info->n_tags++];
        t->ifd   = ifd_id;
        t->tag   = tag;
        t->type  = type;
        t->count = count;
        t->val   = val;
        t->len   = total;
        t->le    = le;
    }
    return rd32(b, base + off + 2 + (size_t)ne * 12, le, sz);
}

static const RM_ExifTag* find_tag(const RM_ExifInfo* info, uint16_t ifd, uint16_t tag) {
    for (uint32_t i = 0; i < info->n_tags; ++i) {
        if (info->tags[i].ifd == ifd && info->tags[i].tag == tag) return &info->tags[i];
    }
    return nullptr;
}

static uint32_t tag_u32(const RM_ExifTag* t) {
    if (!t || !t->val) return 0;
    if (t->type == 3 && t->len >= 2) return rd16(t->val, 0, t->le, t->len);
    if (t->type == 4 && t->len >= 4) return rd32(t->val, 0, t->le, t->len);
    return 0;
}

static void tag_rat(const RM_ExifTag* t, size_t idx, uint32_t* num, uint32_t* den) {
    *num = 0; *den = 1;
    if (!t || !t->val || t->type != 5) return;
    size_t off = idx * 8;
    if (off + 8 > t->len) return;
    *num = rd32(t->val, off, t->le, t->len);
    *den = rd32(t->val, off + 4, t->le, t->len);
    if (*den == 0) *den = 1;
}

RM_Status rm_exif_read_file(const char* path, RM_ExifInfo* out) {
    if (!path || !out) return RM_ERR_ARG;
    memset(out, 0, sizeof(*out));
    FILE* fp = fopen(path, "rb");
    if (!fp) return RM_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return RM_ERR_IO; }
    long fsz = ftell(fp);
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return RM_ERR_IO; }
    if (fsz < 8) { fclose(fp); return RM_OK; }
    if (fsz > 64L * 1024L * 1024L) { fclose(fp); return RM_OK; } /* cap metadata scan */

    uint8_t* buf = (uint8_t*)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return RM_ERR_MEMORY; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf); fclose(fp); return RM_ERR_IO;
    }
    fclose(fp);

    size_t sz = (size_t)fsz;
    size_t base = 0;
    bool found = false;
    if ((buf[0] == 'I' && buf[1] == 'I') || (buf[0] == 'M' && buf[1] == 'M')) {
        base = 0;
        found = true;
    } else if (buf[0] == 0xFF && buf[1] == 0xD8) {
        size_t pos = 2;
        while (pos + 4 <= sz && buf[pos] == 0xFF) {
            uint8_t marker = buf[pos + 1];
            if (marker == 0xDA || marker == 0xD9) break;
            if (marker == 0xD8 || (marker >= 0xD0 && marker <= 0xD7)) { pos += 2; continue; }
            uint16_t seg_len = (uint16_t)(((uint16_t)buf[pos + 2] << 8) | buf[pos + 3]);
            if (seg_len < 2 || pos + 2 + seg_len > sz) break;
            if (marker == 0xE1 && seg_len >= 8 && memcmp(buf + pos + 4, "Exif\0\0", 6) == 0) {
                base = pos + 10;
                found = true;
                break;
            }
            pos += 2 + seg_len;
        }
    }
    if (!found || base + 8 > sz) { free(buf); return RM_OK; }

    int le = -1;
    if (buf[base] == 'I' && buf[base + 1] == 'I') le = 1;
    else if (buf[base] == 'M' && buf[base + 1] == 'M') le = 0;
    if (le < 0 || rd16(buf, base + 2, le, sz) != 0x002A) { free(buf); return RM_OK; }

    uint32_t ifd0_off = rd32(buf, base + 4, le, sz);
    out->raw = buf;
    out->raw_size = sz;
    out->le = le;

    uint32_t next_ifd = parse_ifd(buf, base, sz, le, ifd0_off, 0, out);
    if (next_ifd != 0) out->has_thumb = true;

    const RM_ExifTag* sub_exif = find_tag(out, 0, 0x8769);
    if (sub_exif) parse_ifd(buf, base, sz, le, tag_u32(sub_exif), 1, out);

    const RM_ExifTag* sub_gps = find_tag(out, 0, 0x8825);
    if (sub_gps) parse_ifd(buf, base, sz, le, tag_u32(sub_gps), 2, out);

    return RM_OK;
}

void rm_exif_free(RM_ExifInfo* info) {
    if (!info) return;
    free(info->raw);
    memset(info, 0, sizeof(*info));
}

void rm_exif_format(const RM_ExifInfo* info, char* buf, size_t buf_sz) {
    if (!buf || buf_sz == 0) return;
    buf[0] = '\0';
    if (!info || info->n_tags == 0) {
        snprintf(buf, buf_sz, "  EXIF: (none)\n");
        return;
    }
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, buf_sz - pos, "  EXIF (%u tags, %s):\n",
                            info->n_tags, info->le ? "little-endian" : "big-endian");
    const struct { uint16_t ifd, tag; const char* label; } str_fields[] = {
        {0, 0x010F, "Make"}, {0, 0x0110, "Model"}, {0, 0x0131, "Software"},
        {0, 0x0132, "DateTime"}, {1, 0x9003, "DateTimeOrig"}, {0, 0x013B, "Artist"}
    };
    for (size_t i = 0; i < sizeof(str_fields) / sizeof(str_fields[0]) && pos + 64 < buf_sz; ++i) {
        const RM_ExifTag* t = find_tag(info, str_fields[i].ifd, str_fields[i].tag);
        if (t && t->type == 2 && t->len > 0) {
            int max_s = (int)(t->len < 80 ? t->len : 80);
            pos += (size_t)snprintf(buf + pos, buf_sz - pos, "    %-13s %.*s\n",
                                    str_fields[i].label, max_s, (const char*)t->val);
        }
    }
    const RM_ExifTag* ori = find_tag(info, 0, 0x0112);
    if (ori && pos + 40 < buf_sz) {
        pos += (size_t)snprintf(buf + pos, buf_sz - pos, "    %-13s %u\n", "Orientation", tag_u32(ori));
    }
    const RM_ExifTag* exp = find_tag(info, 1, 0x829A);
    if (exp && pos + 48 < buf_sz) {
        uint32_t n, d; tag_rat(exp, 0, &n, &d);
        pos += (size_t)snprintf(buf + pos, buf_sz - pos, "    %-13s %u/%u s\n", "Exposure", n, d);
    }
    const RM_ExifTag* fn = find_tag(info, 1, 0x829D);
    if (fn && pos + 48 < buf_sz) {
        uint32_t n, d; tag_rat(fn, 0, &n, &d);
        pos += (size_t)snprintf(buf + pos, buf_sz - pos, "    %-13s f/%.1f\n", "Aperture", (double)n / (double)d);
    }
    const RM_ExifTag* iso = find_tag(info, 1, 0x8827);
    if (iso && pos + 40 < buf_sz) {
        pos += (size_t)snprintf(buf + pos, buf_sz - pos, "    %-13s %u\n", "ISO", tag_u32(iso));
    }
    const RM_ExifTag* lat = find_tag(info, 2, 0x0002);
    const RM_ExifTag* lon = find_tag(info, 2, 0x0004);
    if (lat && lon && pos + 80 < buf_sz) {
        uint32_t d1, m1, s1n, s1d, d2, m2, s2n, s2d, dn;
        tag_rat(lat, 0, &d1, &dn); tag_rat(lat, 1, &m1, &dn); tag_rat(lat, 2, &s1n, &s1d);
        tag_rat(lon, 0, &d2, &dn); tag_rat(lon, 1, &m2, &dn); tag_rat(lon, 2, &s2n, &s2d);
        const RM_ExifTag* lr = find_tag(info, 2, 0x0001);
        const RM_ExifTag* orr = find_tag(info, 2, 0x0003);
        const char* ls = (lr && lr->len > 0 && (lr->val[0] == 'S' || lr->val[0] == 's')) ? "S" : "N";
        const char* os = (orr && orr->len > 0 && (orr->val[0] == 'W' || orr->val[0] == 'w')) ? "W" : "E";
        snprintf(buf + pos, buf_sz - pos, "    %-13s %u°%u'%.2f\"%s, %u°%u'%.2f\"%s\n",
                 "GPS", d1, m1, (double)s1n / (double)s1d, ls,
                 d2, m2, (double)s2n / (double)s2d, os);
    }
}

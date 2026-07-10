/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3725
 * Dataset record id: teacher::codenet_8f1c0bce6e62c1d1_variant_b::grounded_direct_v1
 * sample_id: codenet_8f1c0bce6e62c1d1_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void equalize_tiles_u8(const unsigned char *src, unsigned char *dst, int height, int width, int stride, int tile_h, int tile_w)
{
    if (!src || !dst || height <= 0 || width <= 0 || stride < width || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    for (int by = 0; by < height; by += tile_h) {
        int y_end = by + tile_h;
        if (y_end > height) y_end = height;

        for (int bx = 0; bx < width; bx += tile_w) {
            int x_end = bx + tile_w;
            if (x_end > width) x_end = width;

            int count[256];
            for (int i = 0; i < 256; ++i) count[i] = 0;

            for (int y = by; y < y_end; ++y) {
                const unsigned char *row = src + y * stride;
                for (int x = bx; x < x_end; ++x) {
                    ++count[row[x]];
                }
            }

            for (int i = 1; i < 256; ++i) {
                count[i] += count[i - 1];
            }

            int first = 0;
            while (first < 256 && count[first] == 0) {
                ++first;
            }

            int cdf_min = (first < 256) ? count[first] : 0;
            int total = count[255];
            int denom = total - cdf_min;

            for (int y = by; y < y_end; ++y) {
                const unsigned char *srow = src + y * stride;
                unsigned char *drow = dst + y * stride;
                for (int x = bx; x < x_end; ++x) {
                    int v = srow[x];
                    int mapped = v;
                    if (denom > 0) {
                        mapped = (count[v] - cdf_min) * 255 / denom;
                        if (mapped < 0) mapped = 0;
                        if (mapped > 255) mapped = 255;
                    }
                    drow[x] = (unsigned char)mapped;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void equalize_tiles_u8(const unsigned char *src, unsigned char *dst, int height, int width, int stride, int tile_h, int tile_w)
{
    if (!src || !dst || height <= 0 || width <= 0 || stride < width || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    for (int by = 0; by < height; by += tile_h) {
        int y_end = by + tile_h;
        if (y_end > height) y_end = height;

        for (int bx = 0; bx < width; bx += tile_w) {
            int x_end = bx + tile_w;
            if (x_end > width) x_end = width;

            int count[256];
            for (int i = 0; i < 256; ++i) {
                count[i] = 0;
            }

            for (int y = by; y < y_end; ++y) {
                const unsigned char *row = src + y * stride;
                for (int x = bx; x < x_end; ++x) {
                    ++count[row[x]];
                }
            }

            for (int i = 1; i < 256; ++i) {
                count[i] += count[i - 1];
            }

            int first = 0;
            while (first < 256 && count[first] == 0) {
                ++first;
            }

            int cdf_min = (first < 256) ? count[first] : 0;
            int total = count[255];
            int denom = total - cdf_min;

            uint8_t map[256];
            if (denom > 0) {
                for (int i = 0; i < 256; ++i) {
                    int mapped = (count[i] - cdf_min) * 255 / denom;
                    if (mapped < 0) mapped = 0;
                    if (mapped > 255) mapped = 255;
                    map[i] = (uint8_t)mapped;
                }
            } else {
                for (int i = 0; i < 256; ++i) {
                    map[i] = (uint8_t)i;
                }
            }

            for (int y = by; y < y_end; ++y) {
                const uint8_t *srow = (const uint8_t *)(src + y * stride + bx);
                uint8_t *drow = (uint8_t *)(dst + y * stride + bx);
                int rem = x_end - bx;
                int x = 0;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e8m8((size_t)rem);
                    vuint8m8_t pix = __riscv_vle8_v_u8m8(srow + x, vl);
                    vuint8m8_t mapped = __riscv_vluxei8_v_u8m8(map, pix, vl);
                    __riscv_vse8_v_u8m8(drow + x, mapped, vl);
                    x += (int)vl;
                    rem -= (int)vl;
                }
            }
        }
    }
}

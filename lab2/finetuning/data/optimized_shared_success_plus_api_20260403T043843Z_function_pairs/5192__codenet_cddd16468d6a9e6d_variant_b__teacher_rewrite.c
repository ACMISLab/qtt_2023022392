/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5192
 * Dataset record id: teacher::codenet_cddd16468d6a9e6d_variant_b::grounded_direct_v1
 * sample_id: codenet_cddd16468d6a9e6d_variant_b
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
void bitonic_tile_neighbor_accumulate(const int *src, int *scratch, int *dst, int rows, int cols, int tile_w, int ascending) {
    int r, c, base, step, i;

    if (!src || !scratch || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile_w < 2) {
        tile_w = 2;
    }
    ascending = ascending ? 1 : 0;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            scratch[r * cols + c] = src[r * cols + c];
        }
    }

    for (r = 0; r < rows; ++r) {
        for (base = 0; base < cols; base += tile_w) {
            int width = cols - base;
            if (width > tile_w) {
                width = tile_w;
            }

            step = width / 2;
            while (step > 0) {
                for (i = 0; i + step < width; ++i) {
                    int li = r * cols + base + i;
                    int ri = li + step;
                    int lv = scratch[li];
                    int rv = scratch[ri];

                    if ((ascending && lv > rv) || (!ascending && lv < rv)) {
                        scratch[li] = rv;
                        scratch[ri] = lv;
                    }
                }
                step /= 2;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int rr_start = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;
            int cc_start = (c > 0) ? (c - 1) : c;
            int cc_end = (c + 1 < cols) ? (c + 1) : c;
            int rr, cc;
            int sum = 0;
            int count = 0;
            int center = scratch[r * cols + c];

            for (rr = rr_start; rr <= rr_end; ++rr) {
                for (cc = cc_start; cc <= cc_end; ++cc) {
                    sum += scratch[rr * cols + cc];
                    ++count;
                }
            }

            dst[r * cols + c] = center + (sum - center) / count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bitonic_tile_neighbor_accumulate(const int *src, int *scratch, int *dst, int rows, int cols, int tile_w, int ascending)
{
    int r, c, base, step, i;

    if (!src || !scratch || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile_w < 2) {
        tile_w = 2;
    }
    ascending = ascending ? 1 : 0;

    for (r = 0; r < rows; ++r) {
        int row_off = r * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + row_off + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(scratch + row_off + c), v, vl);
            c += (int)vl;
        }
    }

    for (r = 0; r < rows; ++r) {
        for (base = 0; base < cols; base += tile_w) {
            int width = cols - base;
            if (width > tile_w) {
                width = tile_w;
            }

            step = width / 2;
            while (step > 0) {
                for (i = 0; i + step < width; ++i) {
                    int li = r * cols + base + i;
                    int ri = li + step;
                    int lv = scratch[li];
                    int rv = scratch[ri];

                    if ((ascending && lv > rv) || (!ascending && lv < rv)) {
                        scratch[li] = rv;
                        scratch[ri] = lv;
                    }
                }
                step /= 2;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int rr_start = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;
            int cc_start = (c > 0) ? (c - 1) : c;
            int cc_end = (c + 1 < cols) ? (c + 1) : c;
            int rr, cc;
            int sum = 0;
            int count = 0;
            int center = scratch[r * cols + c];

            for (rr = rr_start; rr <= rr_end; ++rr) {
                for (cc = cc_start; cc <= cc_end; ++cc) {
                    sum += scratch[rr * cols + cc];
                    ++count;
                }
            }

            dst[r * cols + c] = center + (sum - center) / count;
        }
    }
}

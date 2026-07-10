/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4868
 * Dataset record id: teacher::codenet_be966e2c6256722e_variant_b::grounded_direct_v1
 * sample_id: codenet_be966e2c6256722e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int accumulate_packed_u8_neighborhood(const unsigned long long *packed, int rows, int cols, int block_rows, int block_cols, unsigned short *dst)
{
    int words_per_row;
    int br, bc, r, c;

    if (packed == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (block_rows <= 0) {
        block_rows = rows;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    words_per_row = (cols + 7) / 8;

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    unsigned int sum = 0;

                    if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                        dst[r * cols + c] = 0;
                        continue;
                    }

                    for (int dr = -1; dr <= 1; ++dr) {
                        const unsigned long long *row_base = packed + (r + dr) * words_per_row;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            unsigned long long word = row_base[cc >> 3];
                            unsigned int shift = (unsigned int)((cc & 7) << 3);
                            sum += (unsigned int)((word >> shift) & 0xFFull);
                        }
                    }

                    dst[r * cols + c] = (unsigned short)sum;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_packed_u8_neighborhood(const unsigned long long *packed, int rows, int cols, int block_rows, int block_cols, unsigned short *dst)
{
    int words_per_row;
    int br, bc, r, c;

    if (packed == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (block_rows <= 0) {
        block_rows = rows;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    words_per_row = (cols + 7) / 8;

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                int row_off = r * cols;

                if (r == 0 || r == rows - 1) {
                    for (c = bc; c < c_end; ++c) {
                        dst[row_off + c] = 0;
                    }
                    continue;
                }

                {
                    int vec_start = bc < 1 ? 1 : bc;
                    int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    const uint8_t *row_m1 = (const uint8_t *)(packed + (r - 1) * words_per_row);
                    const uint8_t *row_0 = (const uint8_t *)(packed + r * words_per_row);
                    const uint8_t *row_p1 = (const uint8_t *)(packed + (r + 1) * words_per_row);

                    for (c = bc; c < vec_start; ++c) {
                        dst[row_off + c] = 0;
                    }

                    int cur = vec_start;
                    while (cur < vec_end) {
                        size_t vl = __riscv_vsetvl_e8m1((size_t)(vec_end - cur));

                        vuint8m1_t t0 = __riscv_vle8_v_u8m1(row_m1 + cur - 1, vl);
                        vuint8m1_t t1 = __riscv_vle8_v_u8m1(row_m1 + cur, vl);
                        vuint8m1_t t2 = __riscv_vle8_v_u8m1(row_m1 + cur + 1, vl);

                        vuint8m1_t m0 = __riscv_vle8_v_u8m1(row_0 + cur - 1, vl);
                        vuint8m1_t m1 = __riscv_vle8_v_u8m1(row_0 + cur, vl);
                        vuint8m1_t m2 = __riscv_vle8_v_u8m1(row_0 + cur + 1, vl);

                        vuint8m1_t b0 = __riscv_vle8_v_u8m1(row_p1 + cur - 1, vl);
                        vuint8m1_t b1 = __riscv_vle8_v_u8m1(row_p1 + cur, vl);
                        vuint8m1_t b2 = __riscv_vle8_v_u8m1(row_p1 + cur + 1, vl);

                        vuint16m2_t acc = __riscv_vwaddu_vv_u16m2(t0, t1, vl);
                        acc = __riscv_vwaddu_wv_u16m2(acc, t2, vl);
                        acc = __riscv_vwaddu_wv_u16m2(acc, m0, vl);
                        acc = __riscv_vwaddu_wv_u16m2(acc, m1, vl);
                        acc = __riscv_vwaddu_wv_u16m2(acc, m2, vl);
                        acc = __riscv_vwaddu_wv_u16m2(acc, b0, vl);
                        acc = __riscv_vwaddu_wv_u16m2(acc, b1, vl);
                        acc = __riscv_vwaddu_wv_u16m2(acc, b2, vl);

                        __riscv_vse16_v_u16m2(dst + row_off + cur, acc, vl);
                        cur += (int)vl;
                    }

                    for (c = vec_end; c < c_end; ++c) {
                        dst[row_off + c] = 0;
                    }
                }
            }
        }
    }

    return 0;
}

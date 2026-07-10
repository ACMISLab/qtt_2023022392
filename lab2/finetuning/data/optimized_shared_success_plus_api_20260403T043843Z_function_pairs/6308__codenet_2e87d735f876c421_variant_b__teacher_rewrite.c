/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6308
 * Dataset record id: teacher::codenet_2e87d735f876c421_variant_b::skeleton_first_v1
 * sample_id: codenet_2e87d735f876c421_variant_b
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
unsigned int merge_rows_and_boxsum3x3(
    const int *src,
    int rows,
    int cols,
    int split_col,
    int *merged,
    int *boxsum
) {
    if (src == 0 || merged == 0 || boxsum == 0 || rows <= 0 || cols <= 0) {
        return 0U;
    }

    if (split_col < 0) {
        split_col = 0;
    } else if (split_col > cols) {
        split_col = cols;
    }

    unsigned int inv_total = 0U;
    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int i = 0;
        int j = split_col;
        int k = 0;

        while (i < split_col && j < cols) {
            int left_val = src[base + i];
            int right_val = src[base + j];
            if (left_val <= right_val) {
                merged[base + k] = left_val;
                i++;
            } else {
                merged[base + k] = right_val;
                j++;
                inv_total += (unsigned int)(split_col - i);
            }
            k++;
        }

        while (i < split_col) {
            merged[base + k] = src[base + i];
            i++;
            k++;
        }

        while (j < cols) {
            merged[base + k] = src[base + j];
            j++;
            k++;
        }

        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int rr_start = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;
            int cc_start = (c > 0) ? (c - 1) : c;
            int cc_end = (c + 1 < cols) ? (c + 1) : c;
            int rr = rr_start;
            int acc = 0;

            while (rr <= rr_end) {
                int cc = cc_start;
                int row_base = rr * cols;
                while (cc <= cc_end) {
                    acc += merged[row_base + cc];
                    cc++;
                }
                rr++;
            }

            boxsum[r * cols + c] = acc;
            c++;
        }
        r++;
    }

    return inv_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int merge_rows_and_boxsum3x3(const int *src, int rows, int cols, int split_col, int *merged, int *boxsum)
{
    if (src == 0 || merged == 0 || boxsum == 0 || rows <= 0 || cols <= 0) {
        return 0U;
    }

    if (split_col < 0) {
        split_col = 0;
    } else if (split_col > cols) {
        split_col = cols;
    }

    const int32_t *src32 = (const int32_t *)src;
    int32_t *merged32 = (int32_t *)merged;
    int32_t *box32 = (int32_t *)boxsum;

    unsigned int inv_total = 0U;

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int i = 0;
        int j = split_col;
        int k = 0;

        while (i < split_col && j < cols) {
            int left_val = (int)src32[base + i];
            int right_val = (int)src32[base + j];
            if (left_val <= right_val) {
                merged32[base + k] = (int32_t)left_val;
                i++;
            } else {
                merged32[base + k] = (int32_t)right_val;
                j++;
                inv_total += (unsigned int)(split_col - i);
            }
            k++;
        }

        while (i < split_col) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(split_col - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(src32 + (base + i), vl);
            __riscv_vse32_v_i32m1(merged32 + (base + k), v, vl);
            i += (int)vl;
            k += (int)vl;
        }

        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(src32 + (base + j), vl);
            __riscv_vse32_v_i32m1(merged32 + (base + k), v, vl);
            j += (int)vl;
            k += (int)vl;
        }

        r++;
    }

    if (boxsum == merged || rows < 3 || cols < 3) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int rr_start = (r > 0) ? (r - 1) : r;
                int rr_end = (r + 1 < rows) ? (r + 1) : r;
                int cc_start = (c > 0) ? (c - 1) : c;
                int cc_end = (c + 1 < cols) ? (c + 1) : c;
                int rr = rr_start;
                int acc = 0;

                while (rr <= rr_end) {
                    int cc = cc_start;
                    int row_base = rr * cols;
                    while (cc <= cc_end) {
                        acc += (int)merged32[row_base + cc];
                        cc++;
                    }
                    rr++;
                }

                box32[r * cols + c] = (int32_t)acc;
                c++;
            }
            r++;
        }

        return inv_total;
    }

    r = 0;
    {
        int c = 0;
        while (c < cols) {
            int rr_start = 0;
            int rr_end = (rows > 1) ? 1 : 0;
            int cc_start = (c > 0) ? (c - 1) : c;
            int cc_end = (c + 1 < cols) ? (c + 1) : c;
            int rr = rr_start;
            int acc = 0;

            while (rr <= rr_end) {
                int cc = cc_start;
                int row_base = rr * cols;
                while (cc <= cc_end) {
                    acc += (int)merged32[row_base + cc];
                    cc++;
                }
                rr++;
            }

            box32[c] = (int32_t)acc;
            c++;
        }
    }

    r = 1;
    while (r < rows - 1) {
        int base = r * cols;

        {
            int c = 0;
            int rr_start = r - 1;
            int rr_end = r + 1;
            int cc_start = 0;
            int cc_end = (cols > 1) ? 1 : 0;
            int rr = rr_start;
            int acc = 0;

            while (rr <= rr_end) {
                int cc = cc_start;
                int row_base = rr * cols;
                while (cc <= cc_end) {
                    acc += (int)merged32[row_base + cc];
                    cc++;
                }
                rr++;
            }

            box32[base + 0] = (int32_t)acc;
        }

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int32_t *rowm1 = merged32 + (base - cols);
            const int32_t *row0 = merged32 + base;
            const int32_t *rowp1 = merged32 + (base + cols);

            vint32m1_t m1_mid = __riscv_vle32_v_i32m1(rowm1 + c, vl);
            vint32m1_t m1_left = __riscv_vslide1up_vx_i32m1(m1_mid, rowm1[c - 1], vl);
            vint32m1_t m1_right = __riscv_vslide1down_vx_i32m1(m1_mid, rowm1[c + (int)vl], vl);
            vint32m1_t s0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(m1_left, m1_mid, vl), m1_right, vl);

            vint32m1_t r0_mid = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t r0_left = __riscv_vslide1up_vx_i32m1(r0_mid, row0[c - 1], vl);
            vint32m1_t r0_right = __riscv_vslide1down_vx_i32m1(r0_mid, row0[c + (int)vl], vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(r0_left, r0_mid, vl), r0_right, vl);

            vint32m1_t p1_mid = __riscv_vle32_v_i32m1(rowp1 + c, vl);
            vint32m1_t p1_left = __riscv_vslide1up_vx_i32m1(p1_mid, rowp1[c - 1], vl);
            vint32m1_t p1_right = __riscv_vslide1down_vx_i32m1(p1_mid, rowp1[c + (int)vl], vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(p1_left, p1_mid, vl), p1_right, vl);

            vint32m1_t total = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(s0, s1, vl), s2, vl);
            __riscv_vse32_v_i32m1(box32 + (base + c), total, vl);

            c += (int)vl;
        }

        {
            int rr_start = r - 1;
            int rr_end = r + 1;
            int cc_start = cols - 2;
            int cc_end = cols - 1;
            int rr = rr_start;
            int acc = 0;

            while (rr <= rr_end) {
                int cc = cc_start;
                int row_base = rr * cols;
                while (cc <= cc_end) {
                    acc += (int)merged32[row_base + cc];
                    cc++;
                }
                rr++;
            }

            box32[base + (cols - 1)] = (int32_t)acc;
        }

        r++;
    }

    if (rows > 1) {
        int last_r = rows - 1;
        int base = last_r * cols;
        int c = 0;
        while (c < cols) {
            int rr_start = last_r - 1;
            int rr_end = last_r;
            int cc_start = (c > 0) ? (c - 1) : c;
            int cc_end = (c + 1 < cols) ? (c + 1) : c;
            int rr = rr_start;
            int acc = 0;

            while (rr <= rr_end) {
                int cc = cc_start;
                int row_base = rr * cols;
                while (cc <= cc_end) {
                    acc += (int)merged32[row_base + cc];
                    cc++;
                }
                rr++;
            }

            box32[base + c] = (int32_t)acc;
            c++;
        }
    }

    return inv_total;
}

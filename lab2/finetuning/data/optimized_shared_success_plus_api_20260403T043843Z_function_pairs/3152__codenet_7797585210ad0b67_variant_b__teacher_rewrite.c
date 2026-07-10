/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3152
 * Dataset record id: teacher::codenet_7797585210ad0b67_variant_b::grounded_direct_v1
 * sample_id: codenet_7797585210ad0b67_variant_b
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
void neighborhood_shift_matrix(const int *src, int *dst, int rows, int cols, int base) {
    if (!src || !dst || rows <= 0 || cols <= 0 || base <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++count;
                }
            }

            int v = (sum / count) + 13;
            v %= base;
            if (v < 0) {
                v += base;
            }
            dst[r * cols + c] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_shift_matrix(const int *src, int *dst, int rows, int cols, int base)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || base <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *dst_row = dst + r * cols;

        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *src_row = src + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src_row[cc];
                        ++count;
                    }
                }
                int v = (sum / count) + 13;
                v %= base;
                if (v < 0) {
                    v += base;
                }
                dst_row[c] = v;
            }
            continue;
        }

        {
            int sum = 0;
            int count = 0;
            int c = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *src_row = src + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src_row[cc];
                    ++count;
                }
            }
            int v = (sum / count) + 13;
            v %= base;
            if (v < 0) {
                v += base;
            }
            dst_row[0] = v;
        }

        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vint32m1_t sumv = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_m1 + c, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_m1 + c + 1, vl), vl);

            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_0 + c - 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_0 + c, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_0 + c + 1, vl), vl);

            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_p1 + c - 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_p1 + c, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row_p1 + c + 1, vl), vl);

            sumv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
            sumv = __riscv_vadd_vx_i32m1(sumv, 13, vl);
            sumv = __riscv_vrem_vx_i32m1(sumv, base, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(sumv, 0, vl);
            vint32m1_t sumv_plus = __riscv_vadd_vx_i32m1(sumv, base, vl);
            sumv = __riscv_vmerge_vvm_i32m1(sumv, sumv_plus, m_neg, vl);
            __riscv_vse32_v_i32m1(dst_row + c, sumv, vl);

            c += (int)vl;
        }

        if (cols > 1) {
            int sum = 0;
            int count = 0;
            int last_c = cols - 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *src_row = src + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = last_c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src_row[cc];
                    ++count;
                }
            }
            int v = (sum / count) + 13;
            v %= base;
            if (v < 0) {
                v += base;
            }
            dst_row[last_c] = v;
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2220
 * Dataset record id: teacher::codenet_508388d0bfd52960_variant_b::grounded_direct_v1
 * sample_id: codenet_508388d0bfd52960_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void neighborhood_decimal_average(const int *src, long *dst, int rows, int cols, int shift) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    long factor = 1;
    for (int i = 0; i < shift; ++i) {
        factor *= 10;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long sum = 0;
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
                    sum += (long)src[rr * cols + cc];
                    count += 1;
                }
            }

            dst[r * cols + c] = (sum * factor) / (long)count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_decimal_average(const int *src, long *dst, int rows, int cols, int shift)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    long factor = 1;
    for (int i = 0; i < shift; ++i) {
        factor *= 10;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long sum = 0;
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
                        sum += (long)src[rr * cols + cc];
                        count += 1;
                    }
                }
                dst[r * cols + c] = (sum * factor) / (long)count;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        for (int r_edge = 0; r_edge <= 1; ++r_edge) {
            int r = (r_edge == 0) ? 0 : (rows - 1);
            long sum = 0;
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
                    sum += (long)src[rr * cols + cc];
                    count += 1;
                }
            }
            dst[r * cols + c] = (sum * factor) / (long)count;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c_edge = 0; c_edge <= 1; ++c_edge) {
            int c = (c_edge == 0) ? 0 : (cols - 1);
            long sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += (long)src[rr * cols + cc];
                    count += 1;
                }
            }
            dst[r * cols + c] = (sum * factor) / (long)count;
        }
    }

    const long factor64 = factor;
    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int *row0 = src + (r - 1) * cols + c;
            const int *row1 = src + r * cols + c;
            const int *row2 = src + (r + 1) * cols + c;

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row0), vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row1 - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row1), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + 1), vl);

            vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(row2 - 1), vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(row2), vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + 1), vl);

            vint64m2_t sum = __riscv_vsext_vf2_i64m2(a0, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(a1, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(a2, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(b0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(b1, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(b2, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(c0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(c1, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(c2, vl), vl);

            vint64m2_t prod = __riscv_vmul_vx_i64m2(sum, (int64_t)factor64, vl);
            vint64m2_t outv = __riscv_vdiv_vx_i64m2(prod, (int64_t)9, vl);

            __riscv_vse64_v_i64m2((int64_t *)(dst + r * cols + c), outv, vl);

            c += (int)vl;
        }
    }
}

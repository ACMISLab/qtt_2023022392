/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2906
 * Dataset record id: teacher::codenet_6b2f236d6ed073df_variant_b::grounded_direct_v1
 * sample_id: codenet_6b2f236d6ed073df_variant_b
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
void neighborhood_blend_with_carry(const int *src, int rows, int cols, int src_stride, const int kernel[3][3], int base, int *dst, int dst_stride)
{
    for (int i = 0; i < rows; ++i) {
        long long carry = 0;
        for (int j = 0; j < cols; ++j) {
            long long sum = 0;
            for (int ki = -1; ki <= 1; ++ki) {
                int r = i + ki;
                if (r < 0) r = 0;
                if (r >= rows) r = rows - 1;
                const int *row_ptr = src + r * src_stride;

                for (int kj = -1; kj <= 1; ++kj) {
                    int c = j + kj;
                    if (c < 0) c = 0;
                    if (c >= cols) c = cols - 1;
                    sum += (long long)row_ptr[c] * (long long)kernel[ki + 1][kj + 1];
                }
            }

            long long mixed = sum + carry;
            if (base > 1) {
                if (mixed >= 0) {
                    carry = mixed / base;
                    dst[i * dst_stride + j] = (int)(mixed - carry * base);
                } else {
                    long long q = -(((-mixed) + base - 1) / base);
                    carry = q;
                    dst[i * dst_stride + j] = (int)(mixed - q * base);
                }
            } else {
                dst[i * dst_stride + j] = (int)mixed;
                carry = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_blend_with_carry(const int *src, int rows, int cols, int src_stride, const int kernel[3][3], int base, int *dst, int dst_stride)
{
    for (int i = 0; i < rows; ++i) {
        long long carry = 0;

        int r0 = i - 1;
        if (r0 < 0) r0 = 0;
        if (r0 >= rows) r0 = rows - 1;
        int r1 = i;
        if (r1 < 0) r1 = 0;
        if (r1 >= rows) r1 = rows - 1;
        int r2 = i + 1;
        if (r2 < 0) r2 = 0;
        if (r2 >= rows) r2 = rows - 1;

        const int *row0 = src + r0 * src_stride;
        const int *row1 = src + r1 * src_stride;
        const int *row2 = src + r2 * src_stride;

        int k00 = kernel[0][0], k01 = kernel[0][1], k02 = kernel[0][2];
        int k10 = kernel[1][0], k11 = kernel[1][1], k12 = kernel[1][2];
        int k20 = kernel[2][0], k21 = kernel[2][1], k22 = kernel[2][2];

        int out_base = i * dst_stride;
        if (cols <= 0) continue;

        {
            int j = 0;
            long long sum = 0;
            for (int ki = -1; ki <= 1; ++ki) {
                int r = i + ki;
                if (r < 0) r = 0;
                if (r >= rows) r = rows - 1;
                const int *row_ptr = src + r * src_stride;
                for (int kj = -1; kj <= 1; ++kj) {
                    int c = j + kj;
                    if (c < 0) c = 0;
                    if (c >= cols) c = cols - 1;
                    sum += (long long)row_ptr[c] * (long long)kernel[ki + 1][kj + 1];
                }
            }

            long long mixed = sum + carry;
            if (base > 1) {
                if (mixed >= 0) {
                    carry = mixed / base;
                    dst[out_base + j] = (int)(mixed - carry * base);
                } else {
                    long long q = -(((-mixed) + base - 1) / base);
                    carry = q;
                    dst[out_base + j] = (int)(mixed - q * base);
                }
            } else {
                dst[out_base + j] = (int)mixed;
                carry = 0;
            }
        }

        for (int j = 1; j < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vl);

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (j - 1)), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k00, vl), vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k01, vl), vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (j + 1)), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k02, vl), vl);

            v = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (j - 1)), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k10, vl), vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k11, vl), vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (j + 1)), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k12, vl), vl);

            v = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (j - 1)), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k20, vl), vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row2 + j), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k21, vl), vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (j + 1)), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vwmul_vx_i64m2(v, k22, vl), vl);

            if (base > 1) {
                for (size_t t = 0; t < vl; ++t) {
                    long long sum = (long long)__riscv_vmv_x_s_i64m2_i64(acc);
                    long long mixed = sum + carry;
                    int idx = j + (int)t;
                    if (mixed >= 0) {
                        carry = mixed / base;
                        dst[out_base + idx] = (int)(mixed - carry * base);
                    } else {
                        long long q = -(((-mixed) + base - 1) / base);
                        carry = q;
                        dst[out_base + idx] = (int)(mixed - q * base);
                    }
                    if (t + 1 < vl) {
                        acc = __riscv_vslidedown_vx_i64m2(acc, 1, vl);
                    }
                }
            } else {
                for (size_t t = 0; t < vl; ++t) {
                    long long sum = (long long)__riscv_vmv_x_s_i64m2_i64(acc);
                    dst[out_base + (j + (int)t)] = (int)sum;
                    if (t + 1 < vl) {
                        acc = __riscv_vslidedown_vx_i64m2(acc, 1, vl);
                    }
                }
                carry = 0;
            }

            j += (int)vl;
        }

        if (cols > 1) {
            int j = cols - 1;
            long long sum = 0;
            for (int ki = -1; ki <= 1; ++ki) {
                int r = i + ki;
                if (r < 0) r = 0;
                if (r >= rows) r = rows - 1;
                const int *row_ptr = src + r * src_stride;
                for (int kj = -1; kj <= 1; ++kj) {
                    int c = j + kj;
                    if (c < 0) c = 0;
                    if (c >= cols) c = cols - 1;
                    sum += (long long)row_ptr[c] * (long long)kernel[ki + 1][kj + 1];
                }
            }

            long long mixed = sum + carry;
            if (base > 1) {
                if (mixed >= 0) {
                    carry = mixed / base;
                    dst[out_base + j] = (int)(mixed - carry * base);
                } else {
                    long long q = -(((-mixed) + base - 1) / base);
                    carry = q;
                    dst[out_base + j] = (int)(mixed - q * base);
                }
            } else {
                dst[out_base + j] = (int)mixed;
                carry = 0;
            }
        }
    }
}

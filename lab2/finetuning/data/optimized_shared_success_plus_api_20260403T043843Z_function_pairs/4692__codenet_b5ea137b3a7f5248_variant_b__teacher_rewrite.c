/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4692
 * Dataset record id: teacher::codenet_b5ea137b3a7f5248_variant_b::grounded_direct_v1
 * sample_id: codenet_b5ea137b3a7f5248_variant_b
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
void mirror_neighborhood_sum(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int left = 0;
        int right = cols - 1;

        while (left <= right) {
            int pass = 0;
            while (pass < 2) {
                int c = (pass == 0) ? left : right;
                if (left == right && pass == 1) {
                    pass++;
                    continue;
                }

                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * cols + cc];
                        }
                        cc++;
                    }
                    rr++;
                }

                dst[r * cols + (cols - 1 - c)] = sum;
                pass++;
            }

            left++;
            right--;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_neighborhood_sum(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src + r * cols;
        int *dst_row = dst + r * cols;

        if (cols == 1) {
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    sum += src[rr * cols];
                }
            }
            dst_row[0] = sum;
            continue;
        }

        // Edge output column j=0 maps to source column c=cols-1.
        {
            const int c = cols - 1;
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const int base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if ((unsigned)cc < (unsigned)cols) {
                        sum += src[base + cc];
                    }
                }
            }
            dst_row[0] = sum;
        }

        if (cols > 2) {
            const int *row_up = (r > 0) ? (src_row - cols) : 0;
            const int *row_dn = (r + 1 < rows) ? (src_row + cols) : 0;
            const long stride = -(long)sizeof(int32_t);

            int j = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                const int c_base = (cols - 1 - j);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                if (row_up) {
                    const int32_t *base = (const int32_t *)(row_up + c_base);
                    vint32m1_t v0 = __riscv_vlse32_v_i32m1(base - 1, stride, vl);
                    vint32m1_t v1 = __riscv_vlse32_v_i32m1(base, stride, vl);
                    vint32m1_t v2 = __riscv_vlse32_v_i32m1(base + 1, stride, vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, v2, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                }

                {
                    const int32_t *base = (const int32_t *)(src_row + c_base);
                    vint32m1_t v0 = __riscv_vlse32_v_i32m1(base - 1, stride, vl);
                    vint32m1_t v1 = __riscv_vlse32_v_i32m1(base, stride, vl);
                    vint32m1_t v2 = __riscv_vlse32_v_i32m1(base + 1, stride, vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, v2, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                }

                if (row_dn) {
                    const int32_t *base = (const int32_t *)(row_dn + c_base);
                    vint32m1_t v0 = __riscv_vlse32_v_i32m1(base - 1, stride, vl);
                    vint32m1_t v1 = __riscv_vlse32_v_i32m1(base, stride, vl);
                    vint32m1_t v2 = __riscv_vlse32_v_i32m1(base + 1, stride, vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, v2, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(dst_row + j), vacc, vl);
                j += (int)vl;
                remaining -= (int)vl;
            }
        }

        // Edge output column j=cols-1 maps to source column c=0.
        {
            const int c = 0;
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const int base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if ((unsigned)cc < (unsigned)cols) {
                        sum += src[base + cc];
                    }
                }
            }
            dst_row[cols - 1] = sum;
        }
    }
}

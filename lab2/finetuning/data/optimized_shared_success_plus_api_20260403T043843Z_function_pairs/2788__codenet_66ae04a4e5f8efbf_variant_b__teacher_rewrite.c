/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2788
 * Dataset record id: teacher::codenet_66ae04a4e5f8efbf_variant_b::grounded_direct_v1
 * sample_id: codenet_66ae04a4e5f8efbf_variant_b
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
void neighborhood_block_divide(const int *src, int rows, int cols, int stride, int divisor, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || divisor == 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long acc = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            acc += (long)src[rr * stride + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }

            long rem = acc;
            long div = divisor;
            int neg = 0;

            if (rem < 0) {
                rem = -rem;
                neg = 1;
            }
            if (div < 0) {
                div = -div;
                neg = !neg;
            }

            long q = 0;
            while (rem >= div) {
                long chunk = div;
                long add = 1;

                while (chunk <= rem - chunk) {
                    chunk += chunk;
                    add += add;
                }

                rem -= chunk;
                q += add;
            }

            dst[r * stride + c] = neg ? -(int)q : (int)q;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_block_divide(const int *src, int rows, int cols, int stride, int divisor, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || divisor == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                long acc = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    const int *rowp = src + rr * stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }
                        acc += (long)rowp[cc];
                    }
                }
                dst[r * stride + c] = (int)(acc / (long)divisor);
            }
            continue;
        }

        {
            int c = 0;
            long acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const int *rowp = src + rr * stride;
                for (int cc = c; cc <= c + 1; ++cc) {
                    if ((unsigned)cc < (unsigned)cols) {
                        acc += (long)rowp[cc];
                    }
                }
            }
            dst[r * stride + c] = (int)(acc / (long)divisor);
        }

        int c = 1;
        while (c < cols - 1) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)((cols - 1) - c));

            const int *row0 = src + (r - 1) * stride + (c - 1);
            const int *row1 = src + r * stride + (c - 1);
            const int *row2 = src + (r + 1) * stride + (c - 1);

            vint32m1_t r0c0 = __riscv_vle32_v_i32m1(row0, vl);
            vint32m1_t r0c1 = __riscv_vle32_v_i32m1(row0 + 1, vl);
            vint32m1_t r0c2 = __riscv_vle32_v_i32m1(row0 + 2, vl);
            vint32m1_t r1c0 = __riscv_vle32_v_i32m1(row1, vl);
            vint32m1_t r1c1 = __riscv_vle32_v_i32m1(row1 + 1, vl);
            vint32m1_t r1c2 = __riscv_vle32_v_i32m1(row1 + 2, vl);
            vint32m1_t r2c0 = __riscv_vle32_v_i32m1(row2, vl);
            vint32m1_t r2c1 = __riscv_vle32_v_i32m1(row2 + 1, vl);
            vint32m1_t r2c2 = __riscv_vle32_v_i32m1(row2 + 2, vl);

            vint64m2_t sum = __riscv_vsext_vf2_i64m2(r0c0, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r0c1, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r0c2, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r1c0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r1c1, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r1c2, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r2c0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r2c1, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(r2c2, vl), vl);

            vint64m2_t q = __riscv_vdiv_vx_i64m2(sum, (long)divisor, vl);
            vint32m1_t q32 = __riscv_vnsra_wx_i32m1(q, 0, vl);
            __riscv_vse32_v_i32m1(dst + r * stride + c, q32, vl);
            c += (int)vl;
        }

        {
            int last = cols - 1;
            long acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const int *rowp = src + rr * stride;
                for (int cc = last - 1; cc <= last; ++cc) {
                    if ((unsigned)cc < (unsigned)cols) {
                        acc += (long)rowp[cc];
                    }
                }
            }
            dst[r * stride + last] = (int)(acc / (long)divisor);
        }
    }
}

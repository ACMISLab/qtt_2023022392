/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4248
 * Dataset record id: teacher::codenet_a333cd1f411bf424_variant_b::grounded_direct_v1
 * sample_id: codenet_a333cd1f411bf424_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void neighborhood_falling_score(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long sum = 0;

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
                    sum += (long long)src[rr * src_stride + cc];
                }
            }

            if (sum < 0) {
                sum = -sum;
            }

            int n = (int)(sum % 13LL) + 3;
            int terms = (n < 6) ? n : 6;
            long long val = 1;

            for (int i = 0; i < terms; ++i) {
                val *= (long long)(n - i);
            }

            dst[r * dst_stride + c] = (int)(val + (sum % 17LL));
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_falling_score(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long sum = 0;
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
                        sum += (long long)src[rr * src_stride + cc];
                    }
                }
                if (sum < 0) {
                    sum = -sum;
                }
                int n = (int)(sum % 13LL) + 3;
                int terms = (n < 6) ? n : 6;
                long long val = 1;
                for (int i = 0; i < terms; ++i) {
                    val *= (long long)(n - i);
                }
                dst[r * dst_stride + c] = (int)(val + (sum % 17LL));
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        for (int rr = 0; rr <= rows - 1; rr += (rows - 1)) {
            long long sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int r2 = rr + dr;
                if (r2 < 0 || r2 >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int c2 = c + dc;
                    if (c2 < 0 || c2 >= cols) {
                        continue;
                    }
                    sum += (long long)src[r2 * src_stride + c2];
                }
            }
            if (sum < 0) {
                sum = -sum;
            }
            int n = (int)(sum % 13LL) + 3;
            int terms = (n < 6) ? n : 6;
            long long val = 1;
            for (int i = 0; i < terms; ++i) {
                val *= (long long)(n - i);
            }
            dst[rr * dst_stride + c] = (int)(val + (sum % 17LL));
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int cc = 0; cc <= cols - 1; cc += (cols - 1)) {
            long long sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int r2 = r + dr;
                if (r2 < 0 || r2 >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int c2 = cc + dc;
                    if (c2 < 0 || c2 >= cols) {
                        continue;
                    }
                    sum += (long long)src[r2 * src_stride + c2];
                }
            }
            if (sum < 0) {
                sum = -sum;
            }
            int n = (int)(sum % 13LL) + 3;
            int terms = (n < 6) ? n : 6;
            long long val = 1;
            for (int i = 0; i < terms; ++i) {
                val *= (long long)(n - i);
            }
            dst[r * dst_stride + cc] = (int)(val + (sum % 17LL));
        }

        const int *row0 = src + (r - 1) * src_stride;
        const int *row1 = src + r * src_stride;
        const int *row2 = src + (r + 1) * src_stride;
        int *drow = dst + r * dst_stride;

        int c = 1;
        const int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 1), vl);

            vint64m2_t sum = __riscv_vsext_vf2_i64m2(v00, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v01, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v02, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v10, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v11, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v12, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v20, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v21, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v22, vl), vl);

            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(sum, 0, vl);
            vint64m2_t sum_neg = __riscv_vneg_v_i64m2(sum, vl);
            vint64m2_t sum_abs = __riscv_vmerge_vvm_i64m2(sum, sum_neg, mneg, vl);

            vint64m2_t rem13 = __riscv_vrem_vx_i64m2(sum_abs, 13, vl);
            vint64m2_t n = __riscv_vadd_vx_i64m2(rem13, 3, vl);
            vint64m2_t rem17 = __riscv_vrem_vx_i64m2(sum_abs, 17, vl);

            vint64m2_t n1 = __riscv_vsub_vx_i64m2(n, 1, vl);
            vint64m2_t n2 = __riscv_vsub_vx_i64m2(n, 2, vl);
            vint64m2_t val = __riscv_vmul_vv_i64m2(n, n1, vl);
            val = __riscv_vmul_vv_i64m2(val, n2, vl);

            vint64m2_t one = __riscv_vmv_v_x_i64m2(1, vl);
            vbool32_t m4 = __riscv_vmsge_vx_i64m2_b32(n, 4, vl);
            vint64m2_t f3 = __riscv_vsub_vx_i64m2(n, 3, vl);
            val = __riscv_vmul_vv_i64m2(val, __riscv_vmerge_vvm_i64m2(one, f3, m4, vl), vl);

            vbool32_t m5 = __riscv_vmsge_vx_i64m2_b32(n, 5, vl);
            vint64m2_t f4 = __riscv_vsub_vx_i64m2(n, 4, vl);
            val = __riscv_vmul_vv_i64m2(val, __riscv_vmerge_vvm_i64m2(one, f4, m5, vl), vl);

            vbool32_t m6 = __riscv_vmsge_vx_i64m2_b32(n, 6, vl);
            vint64m2_t f5 = __riscv_vsub_vx_i64m2(n, 5, vl);
            val = __riscv_vmul_vv_i64m2(val, __riscv_vmerge_vvm_i64m2(one, f5, m6, vl), vl);

            vint64m2_t out64 = __riscv_vadd_vv_i64m2(val, rem17, vl);
            vint32m1_t out32 = __riscv_vncvt_x_x_w_i32m1(out64, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), out32, vl);

            c += (int)vl;
        }
    }
}

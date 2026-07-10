/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3784
 * Dataset record id: teacher::codenet_916e959d72e5d9ca_variant_b::grounded_direct_v1
 * sample_id: codenet_916e959d72e5d9ca_variant_b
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
int matrix_neighborhood_digit_map(const int *matrix, int rows, int cols, int *digit_map) {
    if (matrix == 0 || digit_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            long long v = matrix[rr * cols + cc];
                            if (v < 0) {
                                v = -v;
                            }
                            acc += v;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            int digits = 1;
            while (acc >= 10) {
                acc /= 10;
                digits++;
            }

            digit_map[r * cols + c] = digits;
            c++;
        }
        r++;
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighborhood_digit_map(const int *matrix, int rows, int cols, int *digit_map)
{
    if (matrix == 0 || digit_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + (size_t)r * (size_t)cols;
        const int *row_up = (r > 0) ? (row - cols) : 0;
        const int *row_dn = (r + 1 < rows) ? (row + cols) : 0;
        const int row_base = r * cols;

        {
            long long acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    const int *prow = matrix + (size_t)rr * (size_t)cols;
                    for (int cc = 0; cc <= 1 && cc < cols; ++cc) {
                        long long v = (long long)prow[cc];
                        if (v < 0) v = -v;
                        acc += v;
                    }
                }
            }

            int digits = 1;
            if (acc >= 10LL) digits++;
            if (acc >= 100LL) digits++;
            if (acc >= 1000LL) digits++;
            if (acc >= 10000LL) digits++;
            if (acc >= 100000LL) digits++;
            if (acc >= 1000000LL) digits++;
            if (acc >= 10000000LL) digits++;
            if (acc >= 100000000LL) digits++;
            if (acc >= 1000000000LL) digits++;
            if (acc >= 10000000000LL) digits++;

            digit_map[row_base] = digits;
        }

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                vint64m2_t acc64 = __riscv_vmv_v_x_i64m2(0, vl);

                if (row_up) {
                    const int32_t *p = (const int32_t *)(row_up + (c - 1));
                    for (int k = 0; k < 3; ++k) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(p + k, vl);
                        vint64m2_t t = __riscv_vwmul_vv_i64m2(v, vone32, vl);
                        vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(t, 0, vl);
                        vint64m2_t tneg = __riscv_vneg_v_i64m2(t, vl);
                        t = __riscv_vmerge_vvm_i64m2(t, tneg, neg, vl);
                        acc64 = __riscv_vadd_vv_i64m2(acc64, t, vl);
                    }
                }

                {
                    const int32_t *p = (const int32_t *)(row + (c - 1));
                    for (int k = 0; k < 3; ++k) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(p + k, vl);
                        vint64m2_t t = __riscv_vwmul_vv_i64m2(v, vone32, vl);
                        vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(t, 0, vl);
                        vint64m2_t tneg = __riscv_vneg_v_i64m2(t, vl);
                        t = __riscv_vmerge_vvm_i64m2(t, tneg, neg, vl);
                        acc64 = __riscv_vadd_vv_i64m2(acc64, t, vl);
                    }
                }

                if (row_dn) {
                    const int32_t *p = (const int32_t *)(row_dn + (c - 1));
                    for (int k = 0; k < 3; ++k) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(p + k, vl);
                        vint64m2_t t = __riscv_vwmul_vv_i64m2(v, vone32, vl);
                        vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(t, 0, vl);
                        vint64m2_t tneg = __riscv_vneg_v_i64m2(t, vl);
                        t = __riscv_vmerge_vvm_i64m2(t, tneg, neg, vl);
                        acc64 = __riscv_vadd_vv_i64m2(acc64, t, vl);
                    }
                }

                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);

                vbool32_t m = __riscv_vmsge_vx_i64m2_b32(acc64, 10LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 100LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 1000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 10000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 100000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 1000000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 10000000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 100000000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 1000000000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);
                m = __riscv_vmsge_vx_i64m2_b32(acc64, 10000000000LL, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m, vl), vl);

                __riscv_vse32_v_i32m1((int32_t *)(digit_map + row_base + c), digits, vl);

                c += (int)vl;
            }
        }

        if (cols > 1) {
            const int c = cols - 1;
            long long acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    const int *prow = matrix + (size_t)rr * (size_t)cols;
                    for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                        long long v = (long long)prow[cc];
                        if (v < 0) v = -v;
                        acc += v;
                    }
                }
            }

            int digits = 1;
            if (acc >= 10LL) digits++;
            if (acc >= 100LL) digits++;
            if (acc >= 1000LL) digits++;
            if (acc >= 10000LL) digits++;
            if (acc >= 100000LL) digits++;
            if (acc >= 1000000LL) digits++;
            if (acc >= 10000000LL) digits++;
            if (acc >= 100000000LL) digits++;
            if (acc >= 1000000000LL) digits++;
            if (acc >= 10000000000LL) digits++;

            digit_map[row_base + c] = digits;
        }
    }

    return rows * cols;
}

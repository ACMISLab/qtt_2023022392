/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3102
 * Dataset record id: teacher::codenet_75028aa0d724dd44_variant_b::grounded_direct_v1
 * sample_id: codenet_75028aa0d724dd44_variant_b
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
void neighborhood_factorial_map(const int *matrix, long long *out, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int r_begin = (i > 0) ? (i - 1) : i;
            int r_end = (i + 1 < rows) ? (i + 1) : i;
            int c_begin = (j > 0) ? (j - 1) : j;
            int c_end = (j + 1 < cols) ? (j + 1) : j;

            int neighborhood_sum = 0;
            for (int r = r_begin; r <= r_end; ++r) {
                for (int c = c_begin; c <= c_end; ++c) {
                    neighborhood_sum += matrix[r * cols + c];
                }
            }

            if (neighborhood_sum < 0) {
                neighborhood_sum = -neighborhood_sum;
            }
            if (neighborhood_sum > 20) {
                neighborhood_sum = 20;
            }

            long long product = 1;
            for (int k = 2; k <= neighborhood_sum; ++k) {
                product *= (long long)k;
            }

            out[i * cols + j] = product;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_factorial_map(const int *matrix, long long *out, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    static const int64_t fact[21] = {
        1LL,
        1LL,
        2LL,
        6LL,
        24LL,
        120LL,
        720LL,
        5040LL,
        40320LL,
        362880LL,
        3628800LL,
        39916800LL,
        479001600LL,
        6227020800LL,
        87178291200LL,
        1307674368000LL,
        20922789888000LL,
        355687428096000LL,
        6402373705728000LL,
        121645100408832000LL,
        2432902008176640000LL,
    };

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int r_begin = (i > 0) ? (i - 1) : i;
                int r_end = (i + 1 < rows) ? (i + 1) : i;
                int c_begin = (j > 0) ? (j - 1) : j;
                int c_end = (j + 1 < cols) ? (j + 1) : j;

                int neighborhood_sum = 0;
                for (int r = r_begin; r <= r_end; ++r) {
                    const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
                    for (int c = c_begin; c <= c_end; ++c) {
                        neighborhood_sum += row_ptr[c];
                    }
                }

                if (neighborhood_sum < 0) {
                    neighborhood_sum = -neighborhood_sum;
                }
                if (neighborhood_sum > 20) {
                    neighborhood_sum = 20;
                }

                out[(ptrdiff_t)i * (ptrdiff_t)cols + j] = (long long)fact[neighborhood_sum];
            }
        }
        return;
    }

    for (int i = 0; i < rows; ++i) {
        long long *out_row = out + (ptrdiff_t)i * (ptrdiff_t)cols;

        if (i == 0 || i == rows - 1) {
            for (int j = 0; j < cols; ++j) {
                int r_begin = (i > 0) ? (i - 1) : i;
                int r_end = (i + 1 < rows) ? (i + 1) : i;
                int c_begin = (j > 0) ? (j - 1) : j;
                int c_end = (j + 1 < cols) ? (j + 1) : j;

                int neighborhood_sum = 0;
                for (int r = r_begin; r <= r_end; ++r) {
                    const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
                    for (int c = c_begin; c <= c_end; ++c) {
                        neighborhood_sum += row_ptr[c];
                    }
                }

                if (neighborhood_sum < 0) {
                    neighborhood_sum = -neighborhood_sum;
                }
                if (neighborhood_sum > 20) {
                    neighborhood_sum = 20;
                }

                out_row[j] = (long long)fact[neighborhood_sum];
            }
            continue;
        }

        {
            int j = 0;
            int r_begin = i - 1;
            int r_end = i + 1;
            int c_begin = 0;
            int c_end = (cols > 1) ? 1 : 0;

            int neighborhood_sum = 0;
            for (int r = r_begin; r <= r_end; ++r) {
                const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
                for (int c = c_begin; c <= c_end; ++c) {
                    neighborhood_sum += row_ptr[c];
                }
            }

            if (neighborhood_sum < 0) {
                neighborhood_sum = -neighborhood_sum;
            }
            if (neighborhood_sum > 20) {
                neighborhood_sum = 20;
            }

            out_row[j] = (long long)fact[neighborhood_sum];
        }

        const int *row_up = matrix + (ptrdiff_t)(i - 1) * (ptrdiff_t)cols;
        const int *row_md = matrix + (ptrdiff_t)i * (ptrdiff_t)cols;
        const int *row_dn = matrix + (ptrdiff_t)(i + 1) * (ptrdiff_t)cols;

        int j = 1;
        const int j_end = cols - 1;
        while (j < j_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

            vint32m1_t up_l32 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + j - 1), vl);
            vint32m1_t up_m32 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + j), vl);
            vint32m1_t up_r32 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + j + 1), vl);

            vint32m1_t md_l32 = __riscv_vle32_v_i32m1((const int32_t *)(row_md + j - 1), vl);
            vint32m1_t md_m32 = __riscv_vle32_v_i32m1((const int32_t *)(row_md + j), vl);
            vint32m1_t md_r32 = __riscv_vle32_v_i32m1((const int32_t *)(row_md + j + 1), vl);

            vint32m1_t dn_l32 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + j - 1), vl);
            vint32m1_t dn_m32 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + j), vl);
            vint32m1_t dn_r32 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + j + 1), vl);

            vint64m2_t sum = __riscv_vsext_vf2_i64m2(up_l32, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(up_m32, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(up_r32, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(md_l32, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(md_m32, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(md_r32, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(dn_l32, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(dn_m32, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(dn_r32, vl), vl);

            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(sum, 0, vl);
            vint64m2_t neg = __riscv_vneg_v_i64m2(sum, vl);
            vint64m2_t abs = __riscv_vmerge_vvm_i64m2(sum, neg, mneg, vl);
            abs = __riscv_vmin_vx_i64m2(abs, 20, vl);

            vint64m2_t byte_off = __riscv_vmul_vx_i64m2(abs, 8, vl);
            vuint64m2_t idx = __riscv_vreinterpret_v_i64m2_u64m2(byte_off);
            vint64m2_t vout = __riscv_vloxei64_v_i64m2(fact, idx, vl);

            __riscv_vse64_v_i64m2((int64_t *)(out_row + j), vout, vl);
            j += (int)vl;
        }

        {
            int jj = cols - 1;
            int r_begin = i - 1;
            int r_end = i + 1;
            int c_begin = jj - 1;
            int c_end = jj;

            int neighborhood_sum = 0;
            for (int r = r_begin; r <= r_end; ++r) {
                const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
                for (int c = c_begin; c <= c_end; ++c) {
                    neighborhood_sum += row_ptr[c];
                }
            }

            if (neighborhood_sum < 0) {
                neighborhood_sum = -neighborhood_sum;
            }
            if (neighborhood_sum > 20) {
                neighborhood_sum = 20;
            }

            out_row[jj] = (long long)fact[neighborhood_sum];
        }
    }
}

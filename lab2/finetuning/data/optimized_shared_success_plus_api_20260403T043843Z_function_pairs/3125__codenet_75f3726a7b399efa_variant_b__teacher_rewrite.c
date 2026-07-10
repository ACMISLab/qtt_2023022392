/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3125
 * Dataset record id: teacher::codenet_75f3726a7b399efa_variant_b::grounded_direct_v1
 * sample_id: codenet_75f3726a7b399efa_variant_b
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
long long max_offdiag_block_sum(const int *mat, int rows, int cols, int block_h, int block_w) {
    int br, bc, r, c;
    long long best = 0;
    int has_best = 0;

    if (mat == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            long long sum = 0;

            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                const int *row_ptr = mat + r * cols;
                for (c = bc; c < c_end; ++c) {
                    if (r == c) {
                        continue;
                    }
                    sum += row_ptr[c];
                }
            }

            if (!has_best || sum > best) {
                best = sum;
                has_best = 1;
            }
        }
    }

    return has_best ? best : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_offdiag_block_sum(const int *mat, int rows, int cols, int block_h, int block_w)
{
    int br, bc, r;
    long long best = 0;
    int has_best = 0;

    if (mat == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            long long sum = 0;

            if (c_end > cols) {
                c_end = cols;
            }

            const int c_len = c_end - bc;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)c_len);
            const vint64m2_t vzero2 = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (r = br; r < r_end; ++r) {
                const int *row_ptr = mat + r * cols;

                vint64m2_t vacc = vzero2;
                int c = bc;
                for (; c + (int)vlmax <= c_end; c += (int)vlmax) {
                    vint32m1_t v32 = __riscv_vle32_v_i32m1(row_ptr + c, vlmax);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vlmax);
                    vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
                }

                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(
                    vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
                int64_t row_sum;
                __riscv_vse64_v_i64m1(&row_sum, red, 1);

                for (; c < c_end; ++c) {
                    row_sum += (long long)row_ptr[c];
                }

                if ((unsigned)(r - bc) < (unsigned)c_len && r < cols) {
                    row_sum -= (long long)row_ptr[r];
                }

                sum += (long long)row_sum;
            }

            if (!has_best || sum > best) {
                best = sum;
                has_best = 1;
            }
        }
    }

    return has_best ? best : 0;
}

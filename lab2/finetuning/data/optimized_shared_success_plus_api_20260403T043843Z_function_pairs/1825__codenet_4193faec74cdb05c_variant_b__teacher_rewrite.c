/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1825
 * Dataset record id: teacher::codenet_4193faec74cdb05c_variant_b::grounded_direct_v1
 * sample_id: codenet_4193faec74cdb05c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
double neighborhood_weighted_energy(const double *grid, int rows, int cols, int stride, const double kernel[3][3], double bias, double *out) {
    if (!grid || !kernel || rows <= 0 || cols <= 0 || stride < cols) {
        if (out) {
            *out = 0.0;
        }
        return 0.0;
    }

    double total = bias;

    for (int r = 1; r < rows - 1; ++r) {
        const double *up = grid + (r - 1) * stride;
        const double *mid = grid + r * stride;
        const double *down = grid + (r + 1) * stride;

        for (int c = 1; c < cols - 1; ++c) {
            double local = 0.0;
            local += up[c - 1] * kernel[0][0];
            local += up[c] * kernel[0][1];
            local += up[c + 1] * kernel[0][2];
            local += mid[c - 1] * kernel[1][0];
            local += mid[c] * kernel[1][1];
            local += mid[c + 1] * kernel[1][2];
            local += down[c - 1] * kernel[2][0];
            local += down[c] * kernel[2][1];
            local += down[c + 1] * kernel[2][2];
            total += local;
        }
    }

    total += grid[0] * 0.125;
    total += grid[(rows - 1) * stride + (cols - 1)] * 0.125;

    if (out) {
        *out = total;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double neighborhood_weighted_energy(const double *grid, int rows, int cols, int stride, const double kernel[3][3], double bias, double *out)
{
    if (!grid || !kernel || rows <= 0 || cols <= 0 || stride < cols) {
        if (out) {
            *out = 0.0;
        }
        return 0.0;
    }

    const double k00 = kernel[0][0];
    const double k01 = kernel[0][1];
    const double k02 = kernel[0][2];
    const double k10 = kernel[1][0];
    const double k11 = kernel[1][1];
    const double k12 = kernel[1][2];
    const double k20 = kernel[2][0];
    const double k21 = kernel[2][1];
    const double k22 = kernel[2][2];

    double total = bias;

    if (rows > 2 && cols > 2) {
        const int inner_cols = cols - 2;
        const size_t vlmax = __riscv_vsetvl_e64m1((size_t)inner_cols);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int r = 1; r < rows - 1; ++r) {
            const double *up = grid + (r - 1) * stride;
            const double *mid = grid + r * stride;
            const double *down = grid + (r + 1) * stride;

            int c = 1;
            int remaining = inner_cols;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

                vfloat64m1_t v_up_l = __riscv_vle64_v_f64m1(up + c - 1, vl);
                vfloat64m1_t v_up_m = __riscv_vle64_v_f64m1(up + c, vl);
                vfloat64m1_t v_up_r = __riscv_vle64_v_f64m1(up + c + 1, vl);

                vfloat64m1_t v_mid_l = __riscv_vle64_v_f64m1(mid + c - 1, vl);
                vfloat64m1_t v_mid_m = __riscv_vle64_v_f64m1(mid + c, vl);
                vfloat64m1_t v_mid_r = __riscv_vle64_v_f64m1(mid + c + 1, vl);

                vfloat64m1_t v_down_l = __riscv_vle64_v_f64m1(down + c - 1, vl);
                vfloat64m1_t v_down_m = __riscv_vle64_v_f64m1(down + c, vl);
                vfloat64m1_t v_down_r = __riscv_vle64_v_f64m1(down + c + 1, vl);

                vfloat64m1_t vlocal = __riscv_vfmul_vf_f64m1(v_up_l, k00, vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_up_m, k01, vl), vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_up_r, k02, vl), vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_mid_l, k10, vl), vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_mid_m, k11, vl), vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_mid_r, k12, vl), vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_down_l, k20, vl), vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_down_m, k21, vl), vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, __riscv_vfmul_vf_f64m1(v_down_r, k22, vl), vl);

                vsum = __riscv_vfadd_vv_f64m1(vsum, vlocal, vl);

                c += (int)vl;
                remaining -= (int)vl;
            }
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        total += __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    total += grid[0] * 0.125;
    total += grid[(rows - 1) * stride + (cols - 1)] * 0.125;

    if (out) {
        *out = total;
    }

    return total;
}

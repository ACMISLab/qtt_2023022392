/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4938
 * Dataset record id: teacher::codenet_c13ac3ed41f4ca8d_variant_b::grounded_direct_v1
 * sample_id: codenet_c13ac3ed41f4ca8d_variant_b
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
long long accumulate_sampled_neighborhood(int rows, int cols, const int mat[rows][cols], int d) {
    if (rows <= 2 || cols <= 2 || d <= 0) {
        return 0;
    }

    int row_steps = rows / d;
    int col_steps = cols / d;
    long long sum = 0;

    for (int i = 1; i < row_steps; ++i) {
        int r = i * d;
        if (r >= rows - 1) {
            break;
        }

        for (int j = 1; j < col_steps; ++j) {
            int c = j * d;
            if (c >= cols - 1) {
                break;
            }

            int neighborhood =
                mat[r][c] +
                mat[r - 1][c] + mat[r + 1][c] +
                mat[r][c - 1] + mat[r][c + 1];

            sum += (long long)neighborhood * d;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_sampled_neighborhood(int rows, int cols, const int mat[rows][cols], int d)
{
    if (rows <= 2 || cols <= 2 || d <= 0) {
        return 0;
    }

    int row_steps = rows / d;
    int col_steps = cols / d;

    int i_max = row_steps - 1;
    int j_max = col_steps - 1;
    int i_bound = (rows - 2) / d;
    int j_bound = (cols - 2) / d;
    if (i_max > i_bound) {
        i_max = i_bound;
    }
    if (j_max > j_bound) {
        j_max = j_bound;
    }
    if (i_max < 1 || j_max < 1) {
        return 0;
    }

    const ptrdiff_t stride = (ptrdiff_t)d * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 1; i <= i_max; ++i) {
        const int r = i * d;
        const int32_t *row0 = (const int32_t *)mat[r];
        const int32_t *rowm1 = (const int32_t *)mat[r - 1];
        const int32_t *rowp1 = (const int32_t *)mat[r + 1];

        int remaining = j_max;
        int j = 1;

        while (remaining > 0) {
            const size_t vl = ((size_t)remaining < vlmax) ? (size_t)remaining : vlmax;
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vlmax);

            const size_t c0 = (size_t)j * (size_t)d;
            const int32_t *base_c = row0 + c0;
            const int32_t *base_u = rowm1 + c0;
            const int32_t *base_d = rowp1 + c0;
            const int32_t *base_l = base_c - 1;
            const int32_t *base_r = base_c + 1;

            vint32m1_t vc, vu, vd, vlv, vr;
            if (vl == vlmax) {
                vc = __riscv_vlse32_v_i32m1(base_c, stride, vlmax);
                vu = __riscv_vlse32_v_i32m1(base_u, stride, vlmax);
                vd = __riscv_vlse32_v_i32m1(base_d, stride, vlmax);
                vlv = __riscv_vlse32_v_i32m1(base_l, stride, vlmax);
                vr = __riscv_vlse32_v_i32m1(base_r, stride, vlmax);
            } else {
                vc = __riscv_vlse32_v_i32m1_m(m, base_c, stride, vlmax);
                vu = __riscv_vlse32_v_i32m1_m(m, base_u, stride, vlmax);
                vd = __riscv_vlse32_v_i32m1_m(m, base_d, stride, vlmax);
                vlv = __riscv_vlse32_v_i32m1_m(m, base_l, stride, vlmax);
                vr = __riscv_vlse32_v_i32m1_m(m, base_r, stride, vlmax);
            }

            vint32m1_t vneigh = __riscv_vadd_vv_i32m1(vc, vu, vlmax);
            vneigh = __riscv_vadd_vv_i32m1(vneigh, vd, vlmax);
            vneigh = __riscv_vadd_vv_i32m1(vneigh, vlv, vlmax);
            vneigh = __riscv_vadd_vv_i32m1(vneigh, vr, vlmax);

            const vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vneigh, (int32_t)d, vlmax);
            if (vl == vlmax) {
                vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vlmax);
            } else {
                vacc = __riscv_vadd_vv_i64m2_m(m, vacc, vprod, vlmax);
            }

            j += (int)vl;
            remaining -= (int)vl;
        }
    }

    const vint64m1_t red0 = __riscv_vmv_v_x_i64m1(0, (size_t)1);
    const vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, red0, vlmax);
    int64_t sum = 0;
    __riscv_vse64_v_i64m1(&sum, red, (size_t)1);
    return (long long)sum;
}

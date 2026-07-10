/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3628
 * Dataset record id: teacher::codenet_8b50d13c723a1b1b_simple_seed::grounded_direct_v1
 * sample_id: codenet_8b50d13c723a1b1b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int solve(const int *restrict tax_x, const int *restrict tax_y, int S) {
    int max_value = 0;
    for (int i = 1; i < S; ++i) {
        int xi = tax_x[i];
        int yi = tax_y[i];
        for (int j = i; j < S; ++j) {
            int match = (xi + tax_x[j] == S);
            int candidate = yi + tax_y[j];
            int selected = match ? candidate : max_value;
            max_value = (selected > max_value) ? selected : max_value;
        }
    }
    return max_value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict tax_x, const int *restrict tax_y, int S)
{
    int max_value = 0;

    for (int i = 1; i < S; ++i) {
        const int32_t xi = (int32_t)tax_x[i];
        const int32_t yi = (int32_t)tax_y[i];

        int j = i;
        size_t vl = __riscv_vsetvl_e32m1((size_t)(S - j));
        const int chunk = (int)vl;
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1((int32_t)max_value, vl);

        for (; j + chunk <= S; j += chunk) {
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(tax_x + j), vl);
            vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(tax_y + j), vl);

            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vx, xi, vl);
            vbool32_t nonmatch = __riscv_vmsne_vx_i32m1_b32(vsum, (int32_t)S, vl);

            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vy, yi, vl);
            vint32m1_t vsel = __riscv_vmerge_vxm_i32m1(vcand, 0, nonmatch, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, vsel, vl);
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)max_value, vl);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vl);

        size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1((int32_t *)&max_value, vred, vl1);

        for (; j < S; ++j) {
            if (xi + (int32_t)tax_x[j] == (int32_t)S) {
                int cand = (int)(yi + (int32_t)tax_y[j]);
                if (cand > max_value) max_value = cand;
            }
        }
    }

    return max_value;
}

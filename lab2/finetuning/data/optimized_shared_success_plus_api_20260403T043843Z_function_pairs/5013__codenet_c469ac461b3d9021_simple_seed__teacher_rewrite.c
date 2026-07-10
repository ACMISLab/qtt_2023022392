/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5013
 * Dataset record id: teacher::codenet_c469ac461b3d9021_simple_seed::grounded_direct_v1
 * sample_id: codenet_c469ac461b3d9021_simple_seed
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
    int max_val = 0;
    for (int i = 1; i < S; ++i) {
        for (int j = i; j < S; ++j) {
            int sum_x = tax_x[i] + tax_x[j];
            int sum_y = tax_y[i] + tax_y[j];
            int cand = (sum_x == S) ? sum_y : max_val;
            max_val = (cand > max_val) ? cand : max_val;
        }
    }
    return max_val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict tax_x, const int *restrict tax_y, int S) {
    int max_val = 0;

    for (int i = 1; i < S; ++i) {
        const int32_t xi = (int32_t)tax_x[i];
        const int32_t yi = (int32_t)tax_y[i];

        int j = i;
        size_t rem0 = (size_t)(S - j);
        if (rem0 == 0) {
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32m1(rem0);
        vint32m1_t best_v = __riscv_vmv_v_x_i32m1((int32_t)max_val, vlmax);

        while (j < S) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(S - j));

            vint32m1_t vxj = __riscv_vle32_v_i32m1((const int32_t *)(tax_x + j), vl);
            vint32m1_t vyj = __riscv_vle32_v_i32m1((const int32_t *)(tax_y + j), vl);

            vint32m1_t sumx = __riscv_vadd_vx_i32m1(vxj, xi, vl);
            vint32m1_t sumy = __riscv_vadd_vx_i32m1(vyj, yi, vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sumx, (int32_t)S, vl);
            best_v = __riscv_vmax_vv_i32m1_m(m, best_v, sumy, vl);

            j += (int)vl;
        }

        vint32m1_t red =
            __riscv_vredmax_vs_i32m1_i32m1(best_v, __riscv_vmv_v_x_i32m1((int32_t)max_val, 1),
                                           vlmax);
        int32_t local_max = __riscv_vmv_x_s_i32m1_i32(red);
        if ((int)local_max > max_val) {
            max_val = (int)local_max;
        }
    }

    return max_val;
}

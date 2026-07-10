/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5125
 * Dataset record id: teacher::codenet_c935873909413e4e_simple_seed::grounded_direct_v1
 * sample_id: codenet_c935873909413e4e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void relax_step(int p, int d[10], const int path[10][10], int v[10]) {
    v[p] = 1;
    for (int k = 0; k < 10; ++k) {
        int cand = d[p] + path[p][k];
        if (cand < d[k]) {
            d[k] = cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_step(int p, int d[10], const int path[10][10], int v[10])
{
    v[p] = 1;

    int32_t dp = (int32_t)d[p];
    int idx = 0;
    while (idx < 10) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - idx));

        vint32m1_t v_path = __riscv_vle32_v_i32m1((const int32_t *)&path[p][idx], vl);
        vint32m1_t v_dp = __riscv_vmv_v_x_i32m1(dp, vl);
        vint32m1_t v_cand = __riscv_vadd_vv_i32m1(v_dp, v_path, vl);

        vint32m1_t v_d = __riscv_vle32_v_i32m1((const int32_t *)&d[idx], vl);
        vint32m1_t v_out = __riscv_vmin_vv_i32m1(v_d, v_cand, vl);
        __riscv_vse32_v_i32m1((int32_t *)&d[idx], v_out, vl);

        idx += (int)vl;
    }
}

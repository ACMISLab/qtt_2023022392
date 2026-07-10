/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2002
 * Dataset record id: teacher::codenet_48b4442972acaa98_simple_seed::grounded_direct_v1
 * sample_id: codenet_48b4442972acaa98_simple_seed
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
int solve(const int *restrict X, const int *restrict Y, int S) {
    int MAX = 0;
    for (int i = 1; i < S; ++i) {
        for (int j = i; j < S; ++j) {
            int sum_x = X[i] + X[j];
            int sum_y = Y[i] + Y[j];
            MAX = (sum_x == S && sum_y > MAX) ? sum_y : MAX;
        }
    }
    return MAX;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict X, const int *restrict Y, int S)
{
    if (S <= 1) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < S; ++i) {
        const int32_t xi = (int32_t)X[i];
        const int32_t yi = (int32_t)Y[i];

        for (int j = i; j < S; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(S - j));

            const vint32m1_t vxj = __riscv_vle32_v_i32m1((const int32_t *)(X + j), vl);
            const vint32m1_t vyj = __riscv_vle32_v_i32m1((const int32_t *)(Y + j), vl);

            const vint32m1_t vsx = __riscv_vadd_vx_i32m1(vxj, xi, vl);
            const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsx, (int32_t)S, vl);

            const vint32m1_t vsy = __riscv_vadd_vx_i32m1(vyj, yi, vl);
            const vbool32_t m_inv = __riscv_vmnot_m_b32(m_eq, vl);
            const vint32m1_t vcand = __riscv_vmerge_vxm_i32m1(vsy, 0, m_inv, vl);

            vbest = __riscv_vmax_vv_i32m1(vbest, vcand, vl);
            j += (int)vl;
        }
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}

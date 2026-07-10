/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4768
 * Dataset record id: teacher::codenet_b96bbba217bc3447_simple_seed::grounded_direct_v1
 * sample_id: codenet_b96bbba217bc3447_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int cou(int a, int b, const int *x, int *dp) {
    int llo = 0;
    int total = a * b;
    for (int idx = total - 1; idx >= 0; --idx) {
        int v = x[idx];
        dp[idx] = v;
        llo += (v != 0);
    }
    return llo;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cou(int a, int b, const int *x, int *dp)
{
    int total = a * b;
    if (total <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = total;
    while (idx >= (int)vlmax) {
        idx -= (int)vlmax;

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + idx), vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(dp + idx), vx, vlmax);

        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vlmax);
        vcount = __riscv_vadd_vx_i32m1_m(m_nz, vcount, 1, vlmax);
    }

    int llo = 0;
    for (int i = idx - 1; i >= 0; --i) {
        int v = x[i];
        dp[i] = v;
        llo += (v != 0);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    int vec_sum = 0;
    __riscv_vse32_v_i32m1((int32_t *)&vec_sum, vred, 1);

    return llo + vec_sum;
}

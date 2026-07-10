/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2700
 * Dataset record id: teacher::codenet_63a23ea445e840c9_simple_seed::grounded_direct_v1
 * sample_id: codenet_63a23ea445e840c9_simple_seed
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
void is_prime(int *x, int n){
    for (int i = 0; i < n; ++i){
        int v = x[i];
        int prime = v > 1;
        prime &= (v == 2) | (v % 2 != 0);
        prime &= (v == 3) | (v % 3 != 0);
        x[i] = prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime(int *x, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_eq3 = __riscv_vmseq_vx_i32m1_b32(vx, 3, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t v_gt1 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt1, vl);
        vint32m1_t v_eq2 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_eq2, vl);
        vint32m1_t v_eq3 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_eq3, vl);

        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vint32m1_t v_cond2 = __riscv_vor_vv_i32m1(v_eq2, v_and1, vl);

        vint32m1_t v_rem3 = __riscv_vrem_vx_i32m1(vx, 3, vl);
        vbool32_t m_rem3_nz = __riscv_vmsne_vx_i32m1_b32(v_rem3, 0, vl);
        vint32m1_t v_rem3_nz = __riscv_vmerge_vxm_i32m1(vzero, 1, m_rem3_nz, vl);
        vint32m1_t v_cond3 = __riscv_vor_vv_i32m1(v_eq3, v_rem3_nz, vl);

        vint32m1_t v_prime = __riscv_vand_vv_i32m1(v_gt1, v_cond2, vl);
        v_prime = __riscv_vand_vv_i32m1(v_prime, v_cond3, vl);

        __riscv_vse32_v_i32m1((int32_t *)(x + i), v_prime, vl);

        i += (int)vl;
    }
}

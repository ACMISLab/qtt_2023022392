/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4573
 * Dataset record id: teacher::codenet_b07a349265f2c625_simple_seed::grounded_direct_v1
 * sample_id: codenet_b07a349265f2c625_simple_seed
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
void mark_prime_like(const int *arr, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int x = arr[i];
        out[i] = (x > 1) && ((x == 2) || (x % 2 != 0)) && ((x == 3) || (x % 3 != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_like(const int *arr, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vint32m1_t vx_and1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t m_mod2_ne0 = __riscv_vmsne_vx_i32m1_b32(vx_and1, 0, vl);
        vbool32_t m_cond2 = __riscv_vmor_mm_b32(m_eq2, m_mod2_ne0, vl);

        vbool32_t m_eq3 = __riscv_vmseq_vx_i32m1_b32(vx, 3, vl);
        vint32m1_t q3 = __riscv_vdiv_vx_i32m1(vx, 3, vl);
        vint32m1_t q3_mul3 = __riscv_vmul_vx_i32m1(q3, 3, vl);
        vint32m1_t rem3 = __riscv_vsub_vv_i32m1(vx, q3_mul3, vl);
        vbool32_t m_mod3_ne0 = __riscv_vmsne_vx_i32m1_b32(rem3, 0, vl);
        vbool32_t m_cond3 = __riscv_vmor_mm_b32(m_eq3, m_mod3_ne0, vl);

        vbool32_t m_tmp = __riscv_vmand_mm_b32(m_gt1, m_cond2, vl);
        vbool32_t m_all = __riscv_vmand_mm_b32(m_tmp, m_cond3, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, m_all, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        i += (int)vl;
    }
}

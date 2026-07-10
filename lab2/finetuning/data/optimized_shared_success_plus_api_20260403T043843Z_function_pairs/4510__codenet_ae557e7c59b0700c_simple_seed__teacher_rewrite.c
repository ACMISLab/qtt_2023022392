/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4510
 * Dataset record id: teacher::codenet_ae557e7c59b0700c_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae557e7c59b0700c_simple_seed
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
void is_prime_mark_divisor(const int *nums, int *res, int n, int divisor) {
    for (int i = 0; i < n; ++i) {
        int x = nums[i];
        int composite = (x > divisor) && (x % divisor == 0);
        res[i] = res[i] && !composite;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime_mark_divisor(const int *nums, int *res, int n, int divisor)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vnums = __riscv_vle32_v_i32m1((const int32_t *)(nums + i), vl);
        vint32m1_t vres = __riscv_vle32_v_i32m1((const int32_t *)(res + i), vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vnums, (int32_t)divisor, vl);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vnums, (int32_t)divisor, vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        vint32m1_t vgt = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt, vl);
        vint32m1_t vrem0 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_rem0, vl);
        vint32m1_t vcomp = __riscv_vand_vv_i32m1(vgt, vrem0, vl);

        vbool32_t m_resnz = __riscv_vmsne_vx_i32m1_b32(vres, 0, vl);
        vint32m1_t vres1 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_resnz, vl);

        vint32m1_t vnotcomp = __riscv_vsub_vv_i32m1(vone, vcomp, vl);
        vint32m1_t vout = __riscv_vand_vv_i32m1(vres1, vnotcomp, vl);
        __riscv_vse32_v_i32m1((int32_t *)(res + i), vout, vl);

        i += (int)vl;
    }
}

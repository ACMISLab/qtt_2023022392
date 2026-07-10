/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0669
 * Dataset record id: teacher::codenet_06cc36ca8940fa67_simple_seed::grounded_direct_v1
 * sample_id: codenet_06cc36ca8940fa67_simple_seed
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
void mark_simple_prime_candidates(const int *nums, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int v = nums[i];
        out[i] = (v == 2) || ((v > 2) && (v % 2 != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_simple_prime_candidates(const int *nums, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(nums + i), vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(v, 2, vl);

        vbool32_t m_odd =
            __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(v, 1, vl), 0, vl);

        vbool32_t m_odd_gt2 = __riscv_vmand_mm_b32(m_odd, m_gt2, vl);
        vbool32_t m = __riscv_vmor_mm_b32(m_eq2, m_odd_gt2, vl);

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vr = __riscv_vmerge_vxm_i32m1(vz, 1, m, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vr, vl);
        i += (int)vl;
    }
}

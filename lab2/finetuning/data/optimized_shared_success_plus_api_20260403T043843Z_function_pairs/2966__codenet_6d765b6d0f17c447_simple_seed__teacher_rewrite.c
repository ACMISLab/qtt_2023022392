/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2966
 * Dataset record id: teacher::codenet_6d765b6d0f17c447_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d765b6d0f17c447_simple_seed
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
void prime_like_mask(const int *nums, int *res, int n) {
    for (int i = 0; i < n; ++i) {
        int x = nums[i];
        int ok = (x == 2) || (x == 3) || ((x > 3) && (x % 2 != 0) && (x % 3 != 0));
        res[i] = ok;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_like_mask(const int *nums, int *res, int n)
{
    const int32_t *in = (const int32_t *)nums;
    int32_t *out = (int32_t *)res;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1(in + i, vl);

        vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_is3 = __riscv_vmseq_vx_i32m1_b32(vx, 3, vl);
        vbool32_t m_gt3 = __riscv_vmsgt_vx_i32m1_b32(vx, 3, vl);

        vint32m1_t v_lsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_lsb, 0, vl);

        vint32m1_t v_rem3 = __riscv_vrem_vx_i32m1(vx, 3, vl);
        vbool32_t m_rem3 = __riscv_vmsne_vx_i32m1_b32(v_rem3, 0, vl);

        vbool32_t m_candidate = __riscv_vmand_mm_b32(m_gt3, m_odd, vl);
        m_candidate = __riscv_vmand_mm_b32(m_candidate, m_rem3, vl);

        vbool32_t m_ok = __riscv_vmor_mm_b32(m_is2, m_is3, vl);
        m_ok = __riscv_vmor_mm_b32(m_ok, m_candidate, vl);

        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_zero, v_one, m_ok, vl);

        __riscv_vse32_v_i32m1(out + i, v_out, vl);

        i += (int)vl;
    }
}

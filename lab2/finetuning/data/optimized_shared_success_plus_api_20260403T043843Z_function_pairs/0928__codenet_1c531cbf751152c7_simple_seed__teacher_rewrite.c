/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0928
 * Dataset record id: teacher::codenet_1c531cbf751152c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c531cbf751152c7_simple_seed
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
void is_prime_array_simple(const int *x, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int v = x[i];
        int flag = (v == 2) || (v > 2 && ((v & 1) != 0));
        out[i] = flag;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime_array_simple(const int *x, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vx, 1, vl), 0, vl);
        vbool32_t m_odd_gt2 = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);
        vbool32_t m_flag = __riscv_vmor_mm_b32(m_eq2, m_odd_gt2, vl);

        vint32m1_t vo =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_flag, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vo, vl);

        i += (int)vl;
    }
}

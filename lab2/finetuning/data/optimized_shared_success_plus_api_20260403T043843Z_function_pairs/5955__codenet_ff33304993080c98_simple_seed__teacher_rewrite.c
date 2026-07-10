/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5955
 * Dataset record id: teacher::codenet_ff33304993080c98_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff33304993080c98_simple_seed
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
void is_prime(const int *values, int *flags, int n) {
    for (int i = 0; i < n; ++i) {
        int x = values[i];
        int gt1 = x > 1;
        int odd_or_two = (x == 2) || ((x & 1) != 0);
        flags[i] = gt1 && odd_or_two;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime(const int *values, int *flags, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        vbool32_t m_odd_or_two = __riscv_vmor_mm_b32(m_eq2, m_odd, vl);
        vbool32_t m_ok = __riscv_vmand_mm_b32(m_gt1, m_odd_or_two, vl);

        vint32m1_t vout =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_ok, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vout, vl);

        i += (int)vl;
    }
}

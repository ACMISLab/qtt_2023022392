/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6215
 * Dataset record id: teacher::codenet_ade90e290d16929b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ade90e290d16929b_simple_seed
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
void simple_prime_prefilter(const int *x, int *out, int n) {
    int i = 0;
    while (i < n) {
        int v = x[i];
        out[i] = (v == 2) || ((v > 2) && ((v & 1) != 0));
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_prime_prefilter(const int *x, int *out, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(v, 2, vl);

        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);

        vbool32_t m_gt2_and_odd = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);
        vbool32_t m = __riscv_vmor_mm_b32(m_eq2, m_gt2_and_odd, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5701
 * Dataset record id: teacher::codenet_e8879e317c9cbb74_simple_seed::grounded_direct_v1
 * sample_id: codenet_e8879e317c9cbb74_simple_seed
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
void mark_prime_candidate(const int *x, int *out, int n, int d) {
    for (int i = 0; i < n; ++i) {
        int v = x[i];
        out[i] = (v >= 2) && (v % d != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidate(const int *x, int *out, int n, int d)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vxv = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        vbool32_t m_ge2 = __riscv_vmsgt_vx_i32m1_b32(vxv, 1, vl);

        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vxv, (int32_t)d, vl);
        vbool32_t m_ne0 = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);

        vbool32_t m_ok = __riscv_vmand_mm_b32(m_ge2, m_ne0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_ok, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}

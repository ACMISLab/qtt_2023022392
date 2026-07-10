/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6059
 * Dataset record id: teacher::codenet_4a2d7406f67c5dd0_simple_seed::whitelist_strict_v1
 * sample_id: codenet_4a2d7406f67c5dd0_simple_seed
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
void Sosuu_hantei(const int *values, int *flags, int n, int divisor) {
    int d = divisor == 0 ? 1 : divisor;
    for (int i = 0; i < n; ++i) {
        int v = values[i];
        flags[i] = (v > 1) & (v % d != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Sosuu_hantei(const int *values, int *flags, int n, int divisor)
{
    int d = (divisor == 0) ? 1 : divisor;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vin, 1, vl);

        vint32m1_t vmod = __riscv_vrem_vx_i32m1(vin, d, vl);
        vbool32_t m_ne0 = __riscv_vmsne_vx_i32m1_b32(vmod, 0, vl);

        vint32m1_t v_gt1 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt1, vl);
        vint32m1_t v_ne0 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ne0, vl);
        vint32m1_t vout = __riscv_vand_vv_i32m1(v_gt1, v_ne0, vl);

        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vout, vl);
        i += (int)vl;
    }
}

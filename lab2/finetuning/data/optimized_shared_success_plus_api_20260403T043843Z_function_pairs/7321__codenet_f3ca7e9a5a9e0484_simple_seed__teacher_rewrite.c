/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7321
 * Dataset record id: teacher::codenet_f3ca7e9a5a9e0484_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3ca7e9a5a9e0484_simple_seed
 * split: test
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
int prime_hint_flags(const int *values, int *flags, int n) {
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int x = values[i];
        int flg = (x > 1) && ((x == 2) || (x % 2 != 0)) && ((x == 3) || (x % 3 != 0));
        flags[i] = flg;
        sum += flg;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_hint_flags(const int *values, int *flags, int n)
{
    if (n <= 0) {
        return 0;
    }

    unsigned long vlmax = (unsigned long)__riscv_vsetvl_e32m1((unsigned long)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n;) {
        unsigned long vl = (unsigned long)__riscv_vsetvl_e32m1((unsigned long)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vuint32m1_t uand1 = __riscv_vand_vx_u32m1(ux, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(uand1, 0u, vl);
        vbool32_t m_ok2 = __riscv_vmor_mm_b32(m_eq2, m_odd, vl);

        vbool32_t m_eq3 = __riscv_vmseq_vx_i32m1_b32(vx, 3, vl);
        vuint32m1_t prodhi = __riscv_vmulhu_vx_u32m1(ux, 0xAAAAAAABu, vl);
        vuint32m1_t q = __riscv_vsrl_vx_u32m1(prodhi, 1, vl);
        vuint32m1_t q3 = __riscv_vmul_vx_u32m1(q, 3u, vl);
        vuint32m1_t r = __riscv_vsub_vv_u32m1(ux, q3, vl);
        vbool32_t m_notdiv3 = __riscv_vmsne_vx_u32m1_b32(r, 0u, vl);
        vbool32_t m_ok3 = __riscv_vmor_mm_b32(m_eq3, m_notdiv3, vl);

        vbool32_t m_flg = __riscv_vmand_mm_b32(m_gt1, __riscv_vmand_mm_b32(m_ok2, m_ok3, vl), vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vflg = __riscv_vmerge_vvm_i32m1(vzero, vone, m_flg, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflg, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vflg, vl);

        i += (int)vl;
    }

    unsigned long vlr = (unsigned long)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, v0, vlr);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}

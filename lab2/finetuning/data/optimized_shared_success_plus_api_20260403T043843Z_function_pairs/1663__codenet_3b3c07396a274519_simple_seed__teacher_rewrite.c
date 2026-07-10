/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1663
 * Dataset record id: teacher::codenet_3b3c07396a274519_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b3c07396a274519_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
_Bool isended(const int *restrict st, int n, int arg) {
    _Bool ret = 1;
    for (int i = 0; i < n; ++i) {
        ret = (_Bool)(ret & ((i == arg) | (st[i] == 0)));
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool isended(const int *restrict st, int n, int arg)
{
    if (n <= 0) return 1;

    const int32_t *base = (const int32_t *)st;
    const uint32_t arg_u = (uint32_t)arg;

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vany_bad = vzero;

    for (int i = 0; i < n; i += (int)vl) {
        size_t remaining = (size_t)(n - i);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_eq = __riscv_vmseq_vx_u32m1_b32(idx, arg_u, vl);
        vbool32_t m_not_eq = __riscv_vmnot_m_b32(m_eq, vl);
        m_not_eq = __riscv_vmand_mm_b32(m_not_eq, m_active, vl);

        vint32m1_t vs = __riscv_vle32_v_i32m1_m(m_active, base + i, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vs, 0, vl);

        vbool32_t m_bad = __riscv_vmand_mm_b32(m_not_eq, m_nz, vl);
        vint32m1_t vbad = __riscv_vmerge_vxm_i32m1(vzero, 1, m_bad, vl);
        vany_bad = __riscv_vor_vv_i32m1(vany_bad, vbad, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vany_bad, vzero, vl);
    int32_t any = __riscv_vmv_x_s_i32m1_i32(vsum);
    return (any == 0);
}

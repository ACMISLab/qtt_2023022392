/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7157
 * Dataset record id: teacher::codenet_f9321d717aff46c9_variant_a::grounded_direct_v1
 * sample_id: codenet_f9321d717aff46c9_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long stride_toggle_accumulate(int *a, int n, int stride, int gate, int delta) {
    long total = 0;
    if (a == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = n - 1; i >= 0; --i) {
        int idx = i * stride;
        int v = *(a + idx);

        if (v < gate) {
            v += delta;
        } else if (v > gate) {
            v -= delta;
        } else {
            v = -v;
        }

        *(a + idx) = v;
        total += v;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long stride_toggle_accumulate(int *a, int n, int stride, int gate, int delta)
{
    if (a == 0 || n <= 0)
        return 0;
    if (stride <= 0)
        stride = 1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_byte_stride = -byte_stride;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint32mf2_t vid = __riscv_vid_v_u32mf2(vlmax);
    vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vlmax);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = n - 1;
    while (i >= 0) {
        vbool64_t m_active = __riscv_vmsltu_vx_u32mf2_b64(vid, (uint32_t)(i + 1), vlmax);
        int idx_base = i * stride;
        const int32_t *base = (const int32_t *)(a + idx_base);

        vint32mf2_t v = __riscv_vlse32_v_i32mf2_m(m_active, base, neg_byte_stride, vlmax);
        v = __riscv_vmerge_vvm_i32mf2(vzero32, v, m_active, vlmax);

        vbool64_t m_lt = __riscv_vmslt_vx_i32mf2_b64(v, gate, vlmax);
        vbool64_t m_gt = __riscv_vmsgt_vx_i32mf2_b64(v, gate, vlmax);

        vint32mf2_t v_inc = __riscv_vadd_vx_i32mf2(v, delta, vlmax);
        vint32mf2_t v_dec = __riscv_vsub_vx_i32mf2(v, delta, vlmax);
        vint32mf2_t v_neg = __riscv_vneg_v_i32mf2(v, vlmax);

        vint32mf2_t v_new = v_neg;
        v_new = __riscv_vmerge_vvm_i32mf2(v_new, v_inc, m_lt, vlmax);
        v_new = __riscv_vmerge_vvm_i32mf2(v_new, v_dec, m_gt, vlmax);

        __riscv_vsse32_v_i32mf2_m(m_active, (int32_t *)(a + idx_base), neg_byte_stride, v_new, vlmax);

        v_new = __riscv_vmerge_vvm_i32mf2(vzero32, v_new, m_active, vlmax);
        vint64m1_t v64 = __riscv_vsext_vf2_i64m1(v_new, vlmax);
        vacc = __riscv_vadd_vv_i64m1(vacc, v64, vlmax);

        i -= (int)vlmax;
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, v0, vlmax);
    int64_t lane0;
    __riscv_vse64_v_i64m1(&lane0, vred, 1);
    return (long)lane0;
}

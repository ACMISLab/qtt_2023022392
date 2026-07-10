/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4937
 * Dataset record id: teacher::codenet_c13ac3ed41f4ca8d_variant_a::grounded_direct_v1
 * sample_id: codenet_c13ac3ed41f4ca8d_variant_a
 * split: train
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
int strided_positive_residual_sum(const int *data, int length, int stride, int baseline) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int n = length / stride;
    int sum = 0;

    for (int i = 1; i < n; ++i) {
        int idx = i * stride;
        int v = *(data + idx);

        if (v > baseline) {
            sum += (v - baseline) * stride;
        } else if (v < -baseline) {
            sum -= (-baseline - v);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_positive_residual_sum(const int *data, int length, int stride, int baseline)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int n = length / stride;
    int count = n - 1;
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int *base = data + stride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int neg_baseline = -baseline;

    for (int idx = 0; idx < count; idx += (int)vlmax) {
        int rem = count - idx;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);

        const int *p = base + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_active, p, byte_stride, vlmax);

        vbool32_t m_pos_cmp = __riscv_vmsgt_vx_i32m1_b32(v, baseline, vlmax);
        vbool32_t m_pos = __riscv_vmand_mm_b32(m_active, m_pos_cmp, vlmax);

        vbool32_t m_neg_cmp = __riscv_vmslt_vx_i32m1_b32(v, neg_baseline, vlmax);
        vbool32_t m_neg_raw = __riscv_vmand_mm_b32(m_active, m_neg_cmp, vlmax);
        vbool32_t m_neg = __riscv_vmand_mm_b32(m_neg_raw, __riscv_vmnot_m_b32(m_pos, vlmax), vlmax);

        vint32m1_t pos_delta = __riscv_vsub_vx_i32m1(v, baseline, vlmax);
        vint32m1_t pos_scaled = __riscv_vmul_vx_i32m1(pos_delta, stride, vlmax);
        vint32m1_t neg_adj = __riscv_vadd_vx_i32m1(v, baseline, vlmax);

        vacc = __riscv_vadd_vv_i32m1_m(m_pos, vacc, pos_scaled, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_neg, vacc, neg_adj, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

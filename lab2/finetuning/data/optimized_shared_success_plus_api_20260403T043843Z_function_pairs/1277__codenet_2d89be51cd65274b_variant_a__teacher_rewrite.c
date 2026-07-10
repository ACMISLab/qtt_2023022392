/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1277
 * Dataset record id: teacher::codenet_2d89be51cd65274b_variant_a::grounded_direct_v1
 * sample_id: codenet_2d89be51cd65274b_variant_a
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
int count_unmasked_stride_sum(const unsigned char *mask, const int *x, int n, int stride, int threshold, int *sum_out) {
    int cnt = 0;
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = x[idx];
        if (mask[idx] == 0) {
            if (v > threshold) {
                sum += v - threshold;
            } else {
                sum += v;
            }
            cnt++;
        } else if (v < 0) {
            sum -= v;
        }
    }
    *sum_out = sum;
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_unmasked_stride_sum(const unsigned char *mask,
                              const int *x,
                              int n,
                              int stride,
                              int threshold,
                              int *sum_out)
{
    if (n <= 0) {
        *sum_out = 0;
        return 0;
    }

    ptrdiff_t x_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t m_byte_stride = (ptrdiff_t)stride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)remaining, vlmax);

        const int *x_base = x + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m_active, x_base, x_byte_stride, vlmax);
        vx = __riscv_vmerge_vvm_i32m1(vzero, vx, m_active, vlmax);

        const unsigned char *m_base = mask + (ptrdiff_t)i * (ptrdiff_t)stride;
        vuint8mf4_t vm = __riscv_vlse8_v_u8mf4_m(m_active, m_base, m_byte_stride, vlmax);
        vbool32_t m_mask0 = __riscv_vmseq_vx_u8mf4_b32(vm, 0, vlmax);
        vbool32_t m_unmasked = __riscv_vmand_mm_b32(m_active, m_mask0, vlmax);
        vbool32_t m_masked = __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_mask0, vlmax), vlmax);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vlmax);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vx, threshold, vlmax);
        vint32m1_t vunmasked = __riscv_vmerge_vvm_i32m1(vx, vsub, m_gt, vlmax);
        vint32m1_t vcontrib_unmasked = __riscv_vmerge_vvm_i32m1(vzero, vunmasked, m_unmasked, vlmax);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
        vbool32_t m_masked_neg = __riscv_vmand_mm_b32(m_masked, m_neg, vlmax);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vx, vlmax);
        vint32m1_t vcontrib_masked = __riscv_vmerge_vvm_i32m1(vzero, vneg, m_masked_neg, vlmax);

        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vcontrib_unmasked, vcontrib_masked, vlmax);
        vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vcontrib, vlmax);

        vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(vzero, 1, m_unmasked, vlmax);
        vcnt_acc = __riscv_vadd_vv_i32m1(vcnt_acc, vcnt, vlmax);
    }

    vint32m1_t vsum1 = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
    vint32m1_t vcnt1 = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax);

    *sum_out = __riscv_vmv_x_s_i32m1_i32(vsum1);
    return __riscv_vmv_x_s_i32m1_i32(vcnt1);
}

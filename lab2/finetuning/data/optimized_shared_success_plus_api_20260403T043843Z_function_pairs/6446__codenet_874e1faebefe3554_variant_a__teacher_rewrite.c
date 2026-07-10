/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6446
 * Dataset record id: teacher::codenet_874e1faebefe3554_variant_a::profile_specialized_v1
 * sample_id: codenet_874e1faebefe3554_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
long long clamp_and_weighted_sum(int *arr, int n, int stride, int cap) {
    long long sum = 0;
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);
        if (v > cap) {
            v = cap;
            arr[i] = cap;
        } else if (v < 0) {
            v = 0;
            *(arr + i) = 0;
        }
        sum += (long long)v * (long long)(i + 1);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long clamp_and_weighted_sum(int *arr, int n, int stride, int cap)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    const vuint32mf2_t vid = __riscv_vid_v_u32mf2(vlmax);
    const vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);

    vint64m1_t vacc = vzero64;

    for (int j = 0; j < count; j += (int)vlmax) {
        size_t remaining = (size_t)(count - j);
        vbool64_t m_active = __riscv_vmsltu_vx_u32mf2_b64(vid, remaining, vlmax);

        ptrdiff_t idx_base = (ptrdiff_t)j * (ptrdiff_t)stride;
        int32_t *base = (int32_t *)(arr + idx_base);

        vint32mf2_t v = __riscv_vlse32_v_i32mf2_m(m_active, (const int32_t *)base, byte_stride, vlmax);
        v = __riscv_vmerge_vvm_i32mf2(vzero32, v, m_active, vlmax);

        vbool64_t m_gt_cap = __riscv_vmsgt_vx_i32mf2_b64(v, cap, vlmax);
        m_gt_cap = __riscv_vmand_mm_b64(m_gt_cap, m_active, vlmax);
        vint32mf2_t v_clamped = __riscv_vmerge_vxm_i32mf2(v, cap, m_gt_cap, vlmax);

        vbool64_t m_lt_zero = __riscv_vmslt_vx_i32mf2_b64(v, 0, vlmax);
        m_lt_zero = __riscv_vmand_mm_b64(m_lt_zero, m_active, vlmax);
        m_lt_zero = __riscv_vmand_mm_b64(m_lt_zero, __riscv_vmnot_m_b64(m_gt_cap, vlmax), vlmax);
        v_clamped = __riscv_vmerge_vxm_i32mf2(v_clamped, 0, m_lt_zero, vlmax);

        __riscv_vsse32_v_i32mf2_m(m_active, base, byte_stride, v_clamped, vlmax);

        vint32mf2_t vjoff =
            __riscv_vmul_vx_i32mf2(__riscv_vreinterpret_v_u32mf2_i32mf2(vid), stride, vlmax);
        vint32mf2_t vidx = __riscv_vadd_vx_i32mf2(vjoff, (int32_t)idx_base, vlmax);
        vint32mf2_t vidx_p1 = __riscv_vadd_vx_i32mf2(vidx, 1, vlmax);

        vint64m1_t vval64 = __riscv_vsext_vf2_i64m1(v_clamped, vlmax);
        vint64m1_t vidx64 = __riscv_vsext_vf2_i64m1(vidx_p1, vlmax);
        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vval64, vidx64, vlmax);
        vacc = __riscv_vadd_vv_i64m1(vacc, vprod, vlmax);
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}

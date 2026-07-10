/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2961
 * Dataset record id: teacher::codenet_6d3cf03e9cba5b6f_variant_a::grounded_direct_v1
 * sample_id: codenet_6d3cf03e9cba5b6f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_positive_capped_max(const int *arr, int n, int stride, int cap, int *max_seen) {
    if (arr == 0 || max_seen == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int maxv = arr[0];
    int acc = 0;
    int counted = 0;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];

        if (v > maxv) {
            maxv = v;
        }

        if (v > 0) {
            acc += (v > cap) ? cap : v;
            counted++;
        }
    }

    *max_seen = maxv;
    return counted > 0 ? (acc / counted) : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_positive_capped_max(const int *arr, int n, int stride, int cap, int *max_seen)
{
    if (arr == 0 || max_seen == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int count = ((n - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const int32_t int32_min = (int32_t)(-2147483647 - 1);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(int32_min, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int idx = 0; idx < count; idx += (int)vlmax) {
        const size_t rem = (size_t)(count - idx);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid_u, (uint32_t)rem, vlmax);

        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride);
        const vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);

        const vbool32_t m_not = __riscv_vmnot_m_b32(m, vlmax);
        const vint32m1_t v_for_max = __riscv_vmerge_vxm_i32m1(v, int32_min, m_not, vlmax);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, v_for_max, vlmax);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        m_pos = __riscv_vmand_mm_b32(m_pos, m, vlmax);

        const vint32m1_t vcap = __riscv_vmin_vx_i32m1(v, cap, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(m_pos, vsum, vcap, vlmax);
        vcnt = __riscv_vadd_vv_i32m1_m(m_pos, vcnt, vone, vlmax);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    const vint32m1_t red_sum = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    const int acc = __riscv_vmv_x_s_i32m1_i32(red_sum);

    const vint32m1_t red_cnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    const int counted = __riscv_vmv_x_s_i32m1_i32(red_cnt);

    const vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(int32_min, vlmax);
    const vint32m1_t red_max = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vmin_init, vlmax);
    const int maxv = __riscv_vmv_x_s_i32m1_i32(red_max);

    *max_seen = maxv;
    return counted > 0 ? (acc / counted) : 0;
}

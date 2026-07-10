/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4548
 * Dataset record id: teacher::codenet_afe5374f76b2b373_variant_a::grounded_direct_v1
 * sample_id: codenet_afe5374f76b2b373_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int stride_conditional_reduce(int *arr, int n, int stride, int pivot, int step) {
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (step < 0) step = -step;
    int total = 0;
    for (int i = n - 1; i >= 0; i -= stride) {
        int v = *(arr + i);
        if ((i & 1) == 0) {
            if (v > pivot) v -= step;
        } else {
            if (v < pivot) v += step;
        }
        arr[i] = v;
        total += arr[i];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(int *arr, int n, int stride, int pivot, int step)
{
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (step < 0) step = -step;

    int count = (n - 1) / stride + 1;
    size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
    ptrdiff_t byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(int));

    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    const int stride_is_odd = stride & 1;
    vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vuint32m4_t vid1 = __riscv_vand_vx_u32m4(vid, 1u, vlmax);
    vbool8_t mlane_odd = __riscv_vmsne_vx_u32m4_b8(vid1, 0u, vlmax);
    vbool8_t mlane_even = __riscv_vmseq_vx_u32m4_b8(vid1, 0u, vlmax);

    int processed = 0;
    while (processed + (int)vlmax <= count) {
        int base_index = (n - 1) - processed * stride;
        vint32m4_t v = __riscv_vlse32_v_i32m4((const int *)(arr + base_index), byte_stride, vlmax);

        vbool8_t mgt = __riscv_vmsgt_vx_i32m4_b8(v, pivot, vlmax);
        vbool8_t mlt = __riscv_vmslt_vx_i32m4_b8(v, pivot, vlmax);

        vbool8_t cond_sub;
        vbool8_t cond_add;

        if (!stride_is_odd) {
            if ((base_index & 1) == 0) {
                cond_sub = mgt;
                cond_add = __riscv_vmclr_m_b8(vlmax);
            } else {
                cond_sub = __riscv_vmclr_m_b8(vlmax);
                cond_add = mlt;
            }
        } else {
            vbool8_t meven = ((base_index & 1) == 0) ? mlane_even : mlane_odd;
            vbool8_t modd = ((base_index & 1) == 0) ? mlane_odd : mlane_even;
            cond_sub = __riscv_vmand_mm_b8(meven, mgt, vlmax);
            cond_add = __riscv_vmand_mm_b8(modd, mlt, vlmax);
        }

        vint32m4_t vadj = __riscv_vmv_v_x_i32m4(0, vlmax);
        if (step != 0) {
            vadj = __riscv_vmerge_vxm_i32m4(vadj, -step, cond_sub, vlmax);
            vadj = __riscv_vmerge_vxm_i32m4(vadj, step, cond_add, vlmax);
            v = __riscv_vadd_vv_i32m4(v, vadj, vlmax);
        }

        __riscv_vsse32_v_i32m4(arr + base_index, byte_stride, v, vlmax);
        vacc = __riscv_vadd_vv_i32m4(vacc, v, vlmax);

        processed += (int)vlmax;
    }

    int tail_total = 0;
    for (int t = processed; t < count; ++t) {
        int idx = (n - 1) - t * stride;
        int v = arr[idx];
        if ((idx & 1) == 0) {
            if (v > pivot) v -= step;
        } else {
            if (v < pivot) v += step;
        }
        arr[idx] = v;
        tail_total += v;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    int vec_total = 0;
    __riscv_vse32_v_i32m1(&vec_total, vsum, 1);

    return vec_total + tail_total;
}

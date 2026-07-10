/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6021
 * Dataset record id: teacher::codenet_30ac977dde98af5c_variant_a::whitelist_strict_v1
 * sample_id: codenet_30ac977dde98af5c_variant_a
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
int strided_conditional_reduce(const int *sorted_bounds, int bound_count, int pivot, const int *data, int len, int stride)
{
    if (bound_count <= 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int left = 0;
    int right = bound_count - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (sorted_bounds[mid] <= pivot) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    int active_blocks = left;
    int reduced = 0;
    int block = 0;
    int idx = 0;
    while (idx < len) {
        int v = *(data + idx);
        if (block < active_blocks) {
            reduced += (v > pivot) ? (v - pivot) : v;
        } else {
            reduced += (v < pivot) ? (pivot - v) : -(v - pivot);
        }
        idx += stride;
        block++;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_reduce(const int *sorted_bounds, int bound_count, int pivot, const int *data, int len, int stride)
{
    if (bound_count <= 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int left = 0;
    int right = bound_count - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (sorted_bounds[mid] <= pivot) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    int active_blocks = left;

    int count = (len + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const int32_t *base = (const int32_t *)data;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t v = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vblk = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vblk, (uint32_t)active_blocks, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, pivot, vl);
        vint32m1_t v_sub = __riscv_vsub_vx_i32m1(v, pivot, vl);
        vint32m1_t v_active = __riscv_vmerge_vvm_i32m1(v, v_sub, m_gt, vl);

        vint32m1_t vpivot = __riscv_vmv_v_x_i32m1(pivot, vl);
        vint32m1_t v_inactive = __riscv_vsub_vv_i32m1(vpivot, v, vl);

        vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(v_inactive, v_active, m_active, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v_contrib, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3867
 * Dataset record id: teacher::codenet_93e3b57e735fadeb_variant_a::grounded_direct_v1
 * sample_id: codenet_93e3b57e735fadeb_variant_a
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
int conditional_stride_reduce(const int *arr, int n, int stride, int clamp, int floor_penalty) {
    int acc = 0;
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];

        if (v > clamp) {
            acc += clamp;
        } else if (v < -clamp) {
            acc -= clamp;
        } else {
            acc += v;
        }

        if (((i / stride) & 1) && v < floor_penalty) {
            acc -= (floor_penalty - v);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conditional_stride_reduce(const int *arr, int n, int stride, int clamp, int floor_penalty)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    unsigned long vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int neg_clamp = -clamp;

    for (int idx = 0; idx < count; ) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(count - idx));
        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride);

        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t lt_low = __riscv_vmslt_vx_i32m1_b32(vs, neg_clamp, vl);
        vint32m1_t vclamped = __riscv_vmerge_vxm_i32m1(vs, neg_clamp, lt_low, vl);
        vbool32_t gt_high = __riscv_vmsgt_vx_i32m1_b32(vs, clamp, vl);
        vclamped = __riscv_vmerge_vxm_i32m1(vclamped, clamp, gt_high, vl);

        vint32m1_t vpen = __riscv_vsub_vx_i32m1(vs, floor_penalty, vl);
        vbool32_t lt_floor = __riscv_vmslt_vx_i32m1_b32(vs, floor_penalty, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t viter = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(viter, 1u, vl);
        vbool32_t mask_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vpen_floor = __riscv_vmerge_vvm_i32m1(vzero, vpen, lt_floor, vl);
        vint32m1_t vpen_sel = __riscv_vmerge_vvm_i32m1(vzero, vpen_floor, mask_odd, vl);

        vint32m1_t vdelta = __riscv_vadd_vv_i32m1(vclamped, vpen_sel, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);

        idx += (int)vl;
    }

    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}

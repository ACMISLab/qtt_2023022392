/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5888
 * Dataset record id: teacher::codenet_f8e5694f8a46e7bd_variant_a::grounded_direct_v1
 * sample_id: codenet_f8e5694f8a46e7bd_variant_a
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
int build_strided_prefix_profile(const int *input, int n, int stride, int penalty_limit, int *profile, int *penalty_sum) {
    if (input == 0 || profile == 0 || penalty_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int current_max = input[0];
    int acc = 0;

    for (int i = 0; i < n; ++i) {
        int v = *(input + i * stride);
        if (v > current_max) {
            current_max = v;
        }
        profile[i] = current_max;
    }

    for (int i = 0; i < n; ++i) {
        int base = *(input + i * stride);
        int gap = profile[i] - base;

        if (gap > penalty_limit) {
            acc += penalty_limit;
            profile[i] = base + penalty_limit;
        } else {
            acc += gap;
        }

        if (i > 0 && profile[i] < profile[i - 1] - 1) {
            profile[i] = profile[i - 1] - 1;
        }
    }

    *penalty_sum = acc;
    return current_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prefix_profile(const int *input,
                                 int n,
                                 int stride,
                                 int penalty_limit,
                                 int *profile,
                                 int *penalty_sum)
{
    if (input == 0 || profile == 0 || penalty_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int current_max = input[0];
    int prev_w = (-2147483647 - 1);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base_ptr = (const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vbase = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);

        vint32m1_t vcur = __riscv_vmv_v_x_i32m1(current_max, vl);
        vint32m1_t vmaxp = __riscv_vmax_vv_i32m1(vbase, vcur, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vmaxp, vmaxp, offset, vl);
            vmaxp = __riscv_vmax_vv_i32m1(vmaxp, vshift, vl);
        }

        vint32m1_t vgap = __riscv_vsub_vv_i32m1(vmaxp, vbase, vl);
        vint32m1_t vpen = __riscv_vmin_vx_i32m1(vgap, penalty_limit, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vpen, vl);

        vint32m1_t vprof_pen = __riscv_vadd_vv_i32m1(vbase, vpen, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        vint32m1_t vw = __riscv_vadd_vv_i32m1(vprof_pen, vidx, vl);
        vint32m1_t vprevw = __riscv_vmv_v_x_i32m1(prev_w, vl);
        vw = __riscv_vmax_vv_i32m1(vw, vprevw, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vw, vw, offset, vl);
            vw = __riscv_vmax_vv_i32m1(vw, vshift, vl);
        }

        vint32m1_t vfinal = __riscv_vsub_vv_i32m1(vw, vidx, vl);
        __riscv_vse32_v_i32m1((int32_t *)profile + i, vfinal, vl);

        vint32m1_t vmax_last = __riscv_vslidedown_vx_i32m1(vmaxp, (size_t)(vl - 1), vl);
        current_max = __riscv_vmv_x_s_i32m1_i32(vmax_last);

        vint32m1_t vw_last = __riscv_vslidedown_vx_i32m1(vw, (size_t)(vl - 1), vl);
        prev_w = __riscv_vmv_x_s_i32m1_i32(vw_last);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    *penalty_sum = __riscv_vmv_x_s_i32m1_i32(vsum);
    return current_max;
}

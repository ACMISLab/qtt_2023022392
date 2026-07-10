/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1591
 * Dataset record id: teacher::codenet_38d0b6d3e503e663_variant_a::grounded_direct_v1
 * sample_id: codenet_38d0b6d3e503e663_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int insertion_stride_clip_reduce(int *data, int length, int start, int end, int stride, int clip_limit) {
    int i, j;
    int shifts = 0;
    int reduction = 0;

    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (end > length) {
        end = length;
    }
    if (start >= end) {
        return 0;
    }

    for (i = start + stride; i < end; i += stride) {
        int temp = data[i];
        j = i - stride;
        while (j >= start && temp < data[j]) {
            data[j + stride] = data[j];
            j -= stride;
            shifts++;
        }
        data[j + stride] = temp;
    }

    for (i = start; i < end; i += stride) {
        int *cell = data + i;
        if (*cell > clip_limit) {
            reduction += *cell - clip_limit;
            *cell = clip_limit;
        } else if (*cell < -clip_limit) {
            reduction += -clip_limit - *cell;
            *cell = -clip_limit;
        } else {
            reduction += (*cell >= 0) ? *cell : -*cell;
        }
    }

    return reduction + shifts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insertion_stride_clip_reduce(int *data, int length, int start, int end, int stride, int clip_limit)
{
    int i, j;
    int shifts = 0;
    int reduction = 0;

    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (end > length) {
        end = length;
    }
    if (start >= end) {
        return 0;
    }

    for (i = start + stride; i < end; i += stride) {
        int temp = data[i];
        j = i - stride;
        while (j >= start && temp < data[j]) {
            data[j + stride] = data[j];
            j -= stride;
            shifts++;
        }
        data[j + stride] = temp;
    }

    if (clip_limit < 0) {
        for (i = start; i < end; i += stride) {
            int *cell = data + i;
            if (*cell > clip_limit) {
                reduction += *cell - clip_limit;
                *cell = clip_limit;
            } else if (*cell < -clip_limit) {
                reduction += -clip_limit - *cell;
                *cell = -clip_limit;
            } else {
                reduction += (*cell >= 0) ? *cell : -*cell;
            }
        }
    } else {
        int count = (end - start + stride - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int *base = data + start;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int idx = 0; idx < count; idx += (int)vlmax) {
            size_t remaining = (size_t)count - (size_t)idx;
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            const int *p = base + (ptrdiff_t)idx * (ptrdiff_t)stride;
            vint32m1_t vx = __riscv_vlse32_v_i32m1_m(active, p, byte_stride, vlmax);

            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vx, 31, vlmax);
            vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vx, vsign, vlmax), vsign, vlmax);
            vbool32_t mout = __riscv_vmsgt_vx_i32m1_b32(vabs, clip_limit, vlmax);
            vint32m1_t vcontrib = __riscv_vsub_vx_i32m1_m(mout, vabs, clip_limit, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(active, vacc, vcontrib, vlmax);

            vint32m1_t vclamp_abs = __riscv_vmin_vx_i32m1(vabs, clip_limit, vlmax);
            vint32m1_t vtmp = __riscv_vxor_vv_i32m1(vclamp_abs, vsign, vlmax);
            vint32m1_t vclamped = __riscv_vsub_vv_i32m1(vtmp, vsign, vlmax);

            __riscv_vsse32_v_i32m1_m(active, base + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vclamped, vlmax);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        reduction = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return reduction + shifts;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4105
 * Dataset record id: teacher::codenet_9da402459a130f91_variant_a::grounded_direct_v1
 * sample_id: codenet_9da402459a130f91_variant_a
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
void adjust_by_strided_peaks(const int *src, int n, int stride, int gain_num, int gain_den, int *dst, int *group_max) {
    if (!src || !dst || !group_max || n <= 0) {
        return;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (gain_num < 0) {
        gain_num = 0;
    }
    if (gain_den <= 0) {
        gain_den = 1;
    }
    if (gain_num > gain_den) {
        gain_num = gain_den;
    }

    for (int g = 0; g < stride; ++g) {
        if (g >= n) {
            group_max[g] = 0;
            continue;
        }

        int m = *(src + g);
        for (int i = g + stride; i < n; i += stride) {
            int v = *(src + i);
            if (v > m) {
                m = v;
            }
        }
        group_max[g] = m;
    }

    for (int i = 0; i < n; ++i) {
        int g = i % stride;
        int v = *(src + i);
        int m = group_max[g];

        if (v < m) {
            long long delta = (long long)m - (long long)v;
            long long step = (delta * (long long)gain_num + (gain_den - 1)) / gain_den;
            long long blended = (long long)v + step;
            if (blended > m) {
                blended = m;
            }
            dst[i] = (int)blended;
        } else {
            dst[i] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void adjust_by_strided_peaks(const int *src, int n, int stride, int gain_num, int gain_den, int *dst, int *group_max)
{
    if (!src || !dst || !group_max || n <= 0) {
        return;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (gain_num < 0) {
        gain_num = 0;
    }
    if (gain_den <= 0) {
        gain_den = 1;
    }
    if (gain_num > gain_den) {
        gain_num = gain_den;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int g = 0; g < stride; ++g) {
        if (g >= n) {
            group_max[g] = 0;
            continue;
        }

        int count = (n - g + stride - 1) / stride;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(src[g], vlmax);

        int pos = 0;
        while (pos < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
            vint32m1_t v = __riscv_vlse32_v_i32m1(src + g + pos * stride, byte_stride, vl);
            vmaxv = __riscv_vmax_vv_i32m1(vmaxv, v, vl);
            pos += (int)vl;
        }

        size_t vl = vlmax;
        while (vl > 1) {
            (void)__riscv_vsetvl_e32m1(vl);
            size_t half = (vl + 1u) >> 1;
            vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(vmaxv, half, vl);
            size_t vlh = __riscv_vsetvl_e32m1(half);
            vmaxv = __riscv_vmax_vv_i32m1(vmaxv, shifted, vlh);
            vl = half;
        }

        (void)__riscv_vsetvl_e32m1(1);
        group_max[g] = __riscv_vmv_x_s_i32m1_i32(vmaxv);
    }

    if (gain_num == 0) {
        for (int g = 0; g < stride && g < n; ++g) {
            int count = (n - g + stride - 1) / stride;
            int pos = 0;
            while (pos < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
                vint32m1_t v = __riscv_vlse32_v_i32m1(src + g + pos * stride, byte_stride, vl);
                __riscv_vsse32_v_i32m1(dst + g + pos * stride, byte_stride, v, vl);
                pos += (int)vl;
            }
        }
        return;
    }

    int64_t gain_den64 = (int64_t)gain_den;
    int64_t add64 = (int64_t)(gain_den - 1);
    int64_t gain_num64 = (int64_t)gain_num;

    for (int g = 0; g < stride && g < n; ++g) {
        int m = group_max[g];
        int count = (n - g + stride - 1) / stride;

        int pos = 0;
        while (pos < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));

            const int *ps = src + g + pos * stride;
            int *pd = dst + g + pos * stride;

            vint32m1_t v = __riscv_vlse32_v_i32m1(ps, byte_stride, vl);
            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, m, vl);

            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vint64m2_t m64 = __riscv_vmv_v_x_i64m2((int64_t)m, vl);
            vint64m2_t delta64 = __riscv_vsub_vv_i64m2(m64, v64, vl);

            vint64m2_t prod64 = __riscv_vmul_vx_i64m2(delta64, gain_num64, vl);
            prod64 = __riscv_vadd_vx_i64m2(prod64, add64, vl);
            vint64m2_t step64 = __riscv_vdiv_vx_i64m2(prod64, gain_den64, vl);

            vint64m2_t blended64 = __riscv_vadd_vv_i64m2(v64, step64, vl);
            vint32m1_t blended = __riscv_vnclip_wx_i32m1(blended64, 0, 0, vl);

            vint32m1_t out = __riscv_vmerge_vvm_i32m1(v, blended, lt, vl);
            __riscv_vsse32_v_i32m1(pd, byte_stride, out, vl);

            pos += (int)vl;
        }
    }
}

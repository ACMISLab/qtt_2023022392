/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6763
 * Dataset record id: teacher::codenet_42f618d4b73c3a45_variant_a::grounded_direct_v1
 * sample_id: codenet_42f618d4b73c3a45_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
float remap_strided_accumulate(const float *src, const int *swap_pairs, int pair_count, int width, int stride, float bias, float *dst) {
    if (!src || !swap_pairs || !dst || width <= 0 || stride <= 0 || pair_count < 0) {
        return 0.0f;
    }

    float total = 0.0f;
    for (int start = 0; start < width; ++start) {
        int pos = start;
        for (int k = 0; k < pair_count; ++k) {
            int left = swap_pairs[2 * k];
            int right = swap_pairs[2 * k + 1];
            if (pos == left) {
                pos = right;
            } else if (pos == right) {
                pos = left;
            }
        }

        int src_idx = start * stride;
        int dst_idx = pos * stride;
        float value = src[src_idx];

        if (value > bias) {
            float delta = value - bias;
            dst[dst_idx] += delta;
            total += delta;
        } else {
            float softened = 0.5f * (value + bias);
            dst[dst_idx] += softened;
            total += softened;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float remap_strided_accumulate(const float *src, const int *swap_pairs, int pair_count, int width, int stride, float bias, float *dst)
{
    if (!src || !swap_pairs || !dst || width <= 0 || stride <= 0 || pair_count < 0) {
        return 0.0f;
    }

    int mapped[width];
    for (int start = 0; start < width; ++start) {
        int pos = start;
        for (int k = 0; k < pair_count; ++k) {
            int left = swap_pairs[2 * k];
            int right = swap_pairs[2 * k + 1];
            if (pos == left) {
                pos = right;
            } else if (pos == right) {
                pos = left;
            }
        }
        mapped[start] = pos;
    }

    float total = 0.0f;

    if (src == dst) {
        for (int start = 0; start < width; ++start) {
            int src_idx = start * stride;
            int dst_idx = mapped[start] * stride;
            float value = src[src_idx];
            if (value > bias) {
                float delta = value - bias;
                dst[dst_idx] += delta;
                total += delta;
            } else {
                float softened = 0.5f * (value + bias);
                dst[dst_idx] += softened;
                total += softened;
            }
        }
        return total;
    }

    long byte_stride = (long)stride * (long)sizeof(float);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    uint32_t dst_scale = (uint32_t)((unsigned)stride * (unsigned)sizeof(float));

    for (int i = 0; i < width;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(width - i));
        vfloat32m1_t vsrc = __riscv_vlse32_v_f32m1(src + (ptrdiff_t)i * stride, byte_stride, vl);

        vfloat32m1_t vdelta = __riscv_vfsub_vf_f32m1(vsrc, bias, vl);
        vfloat32m1_t vsoft = __riscv_vfadd_vf_f32m1(vsrc, bias, vl);
        vsoft = __riscv_vfmul_vf_f32m1(vsoft, 0.5f, vl);

        vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(vsrc, bias, vl);
        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vsoft, vdelta, m, vl);

        vuint32m1_t vidx = __riscv_vle32_v_u32m1((const unsigned int *)(mapped + i), vl);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vidx, dst_scale, vl);

        vfloat32m1_t vdst = __riscv_vluxei32_v_f32m1(dst, voff, vl);
        vdst = __riscv_vfadd_vv_f32m1(vdst, vout, vl);
        __riscv_vsuxei32_v_f32m1(dst, voff, vdst, vl);

        vsum = __riscv_vfadd_vv_f32m1(vsum, vout, vl);
        i += (int)vl;
    }

    vfloat32m1_t vtot = __riscv_vfredusum_vs_f32m1_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    total = __riscv_vfmv_f_s_f32m1_f32(vtot);
    return total;
}

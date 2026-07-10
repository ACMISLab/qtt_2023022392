/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1856
 * Dataset record id: teacher::codenet_4265036e81c2f8d8_variant_a::grounded_direct_v1
 * sample_id: codenet_4265036e81c2f8d8_variant_a
 * split: train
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
float stride_threshold_blend(float *array, const float *ref, float *buffer, int len, int stride, float threshold) {
    if (!array || !ref || !buffer || len <= 0) {
        return 0.0f;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < len; ++i) {
        int src = (i * stride) % len;
        float mixed = 0.75f * array[i] + 0.25f * ref[src];
        if (mixed > threshold) {
            buffer[i] = mixed - 0.1f * (mixed - threshold);
        } else {
            buffer[i] = mixed + 0.05f * (threshold - mixed);
        }
    }

    float total_change = 0.0f;
    for (int i = 0; i < len; ++i) {
        float diff = buffer[i] - array[i];
        if (diff < 0.0f) {
            diff = -diff;
        }
        total_change += diff;
        array[i] = buffer[i];
    }

    return total_change;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float stride_threshold_blend(float *array, const float *ref, float *buffer, int len, int stride, float threshold)
{
    if (!array || !ref || !buffer || len <= 0) {
        return 0.0f;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int step = stride % len;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(float);

    int src = 0;
    for (int i = 0; i < len; ) {
        int remaining = len - i;

        int avl = remaining;
        if (step != 0) {
            int no_wrap = ((len - 1 - src) / step) + 1;
            if (avl > no_wrap) {
                avl = no_wrap;
            }
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
        vfloat32m1_t va = __riscv_vle32_v_f32m1(array + i, vl);

        vfloat32m1_t vr;
        if (step == 0) {
            vr = __riscv_vfmv_v_f_f32m1(ref[0], vl);
        } else if (step == 1) {
            vr = __riscv_vle32_v_f32m1(ref + src, vl);
        } else {
            vr = __riscv_vlse32_v_f32m1(ref + src, byte_stride, vl);
        }

        vfloat32m1_t mixed_a = __riscv_vfmul_vf_f32m1(va, 0.75f, vl);
        vfloat32m1_t mixed_r = __riscv_vfmul_vf_f32m1(vr, 0.25f, vl);
        vfloat32m1_t mixed = __riscv_vfadd_vv_f32m1(mixed_a, mixed_r, vl);

        vbool32_t m_hi = __riscv_vmfgt_vf_f32m1_b32(mixed, threshold, vl);
        vfloat32m1_t diff = __riscv_vfsub_vf_f32m1(mixed, threshold, vl);

        vfloat32m1_t adj_lo = __riscv_vfmul_vf_f32m1(diff, 0.05f, vl);
        vfloat32m1_t adj_hi = __riscv_vfmul_vf_f32m1(diff, 0.1f, vl);
        vfloat32m1_t out_lo = __riscv_vfsub_vv_f32m1(mixed, adj_lo, vl);
        vfloat32m1_t out_hi = __riscv_vfsub_vv_f32m1(mixed, adj_hi, vl);
        vfloat32m1_t out = __riscv_vmerge_vvm_f32m1(out_lo, out_hi, m_hi, vl);

        __riscv_vse32_v_f32m1(buffer + i, out, vl);

        if (step != 0) {
            src += step * (int)vl;
            if (src >= len) {
                src -= len;
            }
        }
        i += (int)vl;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < len; i += (int)vlmax) {
        uint32_t rem = (uint32_t)(len - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

        vfloat32m1_t vb = __riscv_vle32_v_f32m1_m(m, buffer + i, vlmax);
        vfloat32m1_t va = __riscv_vle32_v_f32m1_m(m, array + i, vlmax);

        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vb, va, vlmax);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vlmax);
        vacc = __riscv_vfadd_vv_f32m1_m(m, vacc, vabs, vlmax);

        __riscv_vse32_v_f32m1_m(m, array + i, vb, vlmax);
    }

    vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}

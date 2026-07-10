/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2182
 * Dataset record id: teacher::codenet_4f616b525ae8f5e7_variant_a::grounded_direct_v1
 * sample_id: codenet_4f616b525ae8f5e7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
float half_switch_stride_reduce(const float *src, float *dst, int n, int stride, float gate)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    int half = n / 2;
    for (int i = 0; i < half; ++i) {
        int left_idx = (i * stride) % n;
        int right_idx = ((i + half) * stride) % n;
        float left = *(src + left_idx);
        float right = *(src + right_idx);

        if (right - left > gate) {
            *(dst + (2 * i)) = right - left;
            *(dst + (2 * i + 1)) = left;
        } else {
            *(dst + (2 * i)) = left - right;
            *(dst + (2 * i + 1)) = right;
        }
    }

    if ((n & 1) != 0) {
        int mid_idx = ((n - 1) * stride) % n;
        *(dst + (n - 1)) = *(src + mid_idx);
    }

    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = *(dst + i);
        if (v < 0.0f) {
            v = -v;
        }
        if (v > gate) {
            acc += v;
        } else {
            acc += 0.5f * v;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float half_switch_stride_reduce(const float *src, float *dst, int n, int stride, float gate)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    int half = n / 2;
    int s = stride % n;
    int i = 0;
    int left_idx = 0;
    int right_idx = (int)(((long long)half * (long long)stride) % (long long)n);
    ptrdiff_t byte_stride = (ptrdiff_t)s * (ptrdiff_t)sizeof(float);
    ptrdiff_t out_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(float);

    while (i < half) {
        int remaining = half - i;
        int run = remaining;

        if (s != 0) {
            int max_left = ((n - 1 - left_idx) / s) + 1;
            int max_right = ((n - 1 - right_idx) / s) + 1;
            if (run > max_left) run = max_left;
            if (run > max_right) run = max_right;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)run);

        vfloat32m1_t vleft = __riscv_vlse32_v_f32m1(src + left_idx, byte_stride, vl);
        vfloat32m1_t vright = __riscv_vlse32_v_f32m1(src + right_idx, byte_stride, vl);
        vfloat32m1_t vdiff_rl = __riscv_vfsub_vv_f32m1(vright, vleft, vl);
        vfloat32m1_t vdiff_lr = __riscv_vfsub_vv_f32m1(vleft, vright, vl);

        vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(vdiff_rl, gate, vl);
        vfloat32m1_t vout0 = __riscv_vmerge_vvm_f32m1(vdiff_lr, vdiff_rl, m, vl);
        vfloat32m1_t vout1 = __riscv_vmerge_vvm_f32m1(vright, vleft, m, vl);

        float *out0p = dst + (2 * i);
        __riscv_vsse32_v_f32m1(out0p, out_stride, vout0, vl);
        __riscv_vsse32_v_f32m1(out0p + 1, out_stride, vout1, vl);

        i += (int)vl;
        left_idx = (int)(((long long)left_idx + (long long)vl * (long long)s) % (long long)n);
        right_idx = (int)(((long long)right_idx + (long long)vl * (long long)s) % (long long)n);
    }

    if ((n & 1) != 0) {
        int mid_idx = (int)(((long long)(n - 1) * (long long)stride) % (long long)n);
        dst[n - 1] = src[mid_idx];
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int k = 0; k < n; k += (int)vlmax) {
        int rem = n - k;
        vfloat32m1_t v;
        if (rem >= (int)vlmax) {
            v = __riscv_vle32_v_f32m1(dst + k, vlmax);
        } else {
            vbool32_t mtail = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            v = __riscv_vle32_v_f32m1_m(mtail, dst + k, vlmax);
            v = __riscv_vmerge_vvm_f32m1(vzero, v, mtail, vlmax);
        }

        v = __riscv_vfabs_v_f32m1(v, vlmax);
        vfloat32m1_t vhalf = __riscv_vfmul_vf_f32m1(v, 0.5f, vlmax);
        vbool32_t mgt = __riscv_vmfgt_vf_f32m1_b32(v, gate, vlmax);
        vfloat32m1_t vsel = __riscv_vmerge_vvm_f32m1(vhalf, v, mgt, vlmax);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vsel, vlmax);
    }

    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float acc = __riscv_vfmv_f_s_f32m1_f32(vsum);
    return acc;
}

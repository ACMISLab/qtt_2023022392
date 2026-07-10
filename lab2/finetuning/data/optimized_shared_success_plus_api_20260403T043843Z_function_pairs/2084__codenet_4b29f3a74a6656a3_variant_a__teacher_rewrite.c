/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2084
 * Dataset record id: teacher::codenet_4b29f3a74a6656a3_variant_a::grounded_direct_v1
 * sample_id: codenet_4b29f3a74a6656a3_variant_a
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
float reduce_strided_multiples_filter(const float *src, float *buf, int n, int stride, float threshold) {
    if (src == 0 || buf == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    for (int i = 0; i < n; ++i) {
        buf[i] = src[i];
    }

    for (int base = 2; base < n; ++base) {
        float seed = buf[base];
        if (seed > 0.0f) {
            for (int j = base + base; j < n; j += base) {
                float candidate = buf[j] - 0.25f * seed;
                if (candidate >= threshold) {
                    buf[j] = candidate;
                } else {
                    buf[j] = 0.5f * (buf[j] + seed);
                }
            }
        }
    }

    float total = 0.0f;
    for (int i = 0; i < n; i += stride) {
        if (buf[i] > threshold * 0.5f) {
            total += buf[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float reduce_strided_multiples_filter(const float *src, float *buf, int n, int stride, float threshold)
{
    if (src == 0 || buf == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + i, vl);
        __riscv_vse32_v_f32m1(buf + i, vsrc, vl);
        i += (int)vl;
    }

    for (int base = 2; base < n; ++base) {
        float seed = buf[base];
        if (seed > 0.0f) {
            int max_k = (n - 1) / base;
            ptrdiff_t byte_stride = (ptrdiff_t)base * (ptrdiff_t)sizeof(float);
            float delta = -0.25f * seed;
            for (int k = 2; k <= max_k; ) {
                int remaining = max_k - k + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                float *ptr = buf + (ptrdiff_t)base * (ptrdiff_t)k;

                vfloat32m1_t vold = __riscv_vlse32_v_f32m1(ptr, byte_stride, vl);
                vfloat32m1_t vcand = __riscv_vfadd_vf_f32m1(vold, delta, vl);
                vbool32_t keep = __riscv_vmfge_vf_f32m1_b32(vcand, threshold, vl);
                vfloat32m1_t vavg = __riscv_vfadd_vf_f32m1(vold, seed, vl);
                vavg = __riscv_vfmul_vf_f32m1(vavg, 0.5f, vl);
                vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vavg, vcand, keep, vl);
                __riscv_vsse32_v_f32m1(ptr, byte_stride, vout, vl);

                k += (int)vl;
            }
        }
    }

    float half_threshold = threshold * 0.5f;
    int count = (n - 1) / stride + 1;
    ptrdiff_t red_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    size_t idx = 0;
    const size_t count_u = (size_t)count;
    size_t vlmax = __riscv_vsetvl_e32m1(count_u);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    while (idx < count_u) {
        size_t vl = __riscv_vsetvl_e32m1(count_u - idx);
        const float *ptr = buf + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vfloat32m1_t v = __riscv_vlse32_v_f32m1(ptr, red_stride, vl);
        vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(v, half_threshold, vl);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vsel = __riscv_vmerge_vvm_f32m1(vzero, v, m, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vsel, vl);

        idx += vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vres = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6837
 * Dataset record id: teacher::codenet_62ec0606cf284878_variant_a::grounded_direct_v1
 * sample_id: codenet_62ec0606cf284878_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int build_strided_activity_profile(const int *a, int len, int stride, int *profile, int profile_len) {
    int i, k;
    int sample_count = 0;
    long long max_abs = 0;

    if (a == 0 || profile == 0 || len <= 0 || stride <= 0 || profile_len <= 0) {
        return 0;
    }

    for (i = 0; i < len; ++i) {
        long long v = (long long)a[i];
        long long mag = v < 0 ? -v : v;
        if (mag > max_abs) {
            max_abs = mag;
        }
    }

    for (k = 0; k < profile_len; ++k) {
        profile[k] = 0;
    }

    if (max_abs == 0) {
        for (i = 0; i < len; i += stride) {
            profile[0] += 1;
            sample_count += 1;
        }
        return sample_count;
    }

    for (i = 0; i < len; i += stride) {
        const int *cur = a + i;
        long long v = (long long)(*cur);
        long long mag = v < 0 ? -v : v;
        int bin = (int)((mag * (profile_len - 1)) / max_abs);

        profile[bin] += 1;
        sample_count += 1;

        if (i >= stride) {
            const int *prev = cur - stride;
            if (*cur > *prev) {
                int next_bin = bin + 1;
                if (next_bin >= profile_len) {
                    next_bin = profile_len - 1;
                }
                profile[next_bin] += *cur - *prev;
            }
        }
    }

    for (k = 1; k < profile_len; ++k) {
        profile[k] += profile[k - 1];
    }

    return sample_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_activity_profile(const int *a, int len, int stride, int *profile, int profile_len) {
    int sample_count = 0;
    unsigned int max_abs_u = 0;

    if (a == 0 || profile == 0 || len <= 0 || stride <= 0 || profile_len <= 0) {
        return 0;
    }

    {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vuint32m1_t vmax = __riscv_vmv_v_x_u32m1(0u, vlmax);

        for (int i = 0; i < len; i += (int)vlmax) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
            vint32m1_t mag_s = __riscv_vsub_vv_i32m1(x, sign, vl);
            vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(mag_s);
            vmax = __riscv_vmaxu_vv_u32m1(vmax, mag, vl);
        }

        __riscv_vsetvl_e32m1(vlmax);
        vuint32m1_t red = __riscv_vredmaxu_vs_u32m1_u32m1(vmax, __riscv_vmv_v_x_u32m1(0u, vlmax), vlmax);
        max_abs_u = __riscv_vmv_x_s_u32m1_u32(red);
    }

    for (int k = 0; k < profile_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(profile_len - k));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(profile + k), zeros, vl);
        k += (int)vl;
    }

    if (max_abs_u == 0u) {
        sample_count = (len + stride - 1) / stride;
        profile[0] += sample_count;
        return sample_count;
    }

    long long max_abs = (long long)max_abs_u;
    const int total_samples = (len + stride - 1) / stride;

    long long prev_value = 0;
    for (int s = 0; s < total_samples; ++s) {
        long long cur = (long long)a[s * stride];
        long long mag = cur < 0 ? -cur : cur;
        int bin = (int)((mag * (long long)(profile_len - 1)) / max_abs);

        profile[bin] += 1;

        if (s != 0 && cur > prev_value) {
            int next_bin = bin + 1;
            if (next_bin >= profile_len) {
                next_bin = profile_len - 1;
            }
            profile[next_bin] += (int)(cur - prev_value);
        }

        prev_value = cur;
    }

    sample_count = total_samples;
    for (int k = 1; k < profile_len; ++k) {
        profile[k] += profile[k - 1];
    }

    return sample_count;
}

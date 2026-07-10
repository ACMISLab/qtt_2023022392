/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2694
 * Dataset record id: teacher::codenet_636d3e477f166708_simple_seed::grounded_direct_v1
 * sample_id: codenet_636d3e477f166708_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void codenet_simple_seed_fp_v1(float *restrict y, const float *restrict x, int n, int k) {
    for (int i = 0; i < n; ++i) {
        int res = i + 1;
        long long temp = (long long)res;
        double xar = 1.0;
        long long kk = (long long)k - 1;

        while (temp >= 1 && temp <= kk) {
            temp *= 2;
            xar *= 0.5;
        }

        y[i] = (float)((double)x[i] * xar);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(float *restrict y, const float *restrict x, int n, int k)
{
    if (n <= 0) return;

    long long kk = (long long)k - 1;
    int i = 0;

    if (kk < 1) {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            __riscv_vse32_v_f32m1(y + i, vx, vl);
            i += (int)vl;
        }
        return;
    }

    while (i < n) {
        long long res = (long long)i + 1;
        float scale = 1.0f;
        int end = n;

        if (res <= kk) {
            unsigned long long q = (unsigned long long)(kk / res); /* >= 1 */
            int bits = (int)(sizeof(unsigned long long) * 8);
            int t = bits - __builtin_clzll(q); /* bit_length(q), 1..bits */
            scale = __builtin_ldexpf(1.0f, -t);

            unsigned long long low = 1ULL << (unsigned)(t - 1);
            long long upper_res = kk / (long long)low; /* >= res */
            end = (upper_res < (long long)n) ? (int)upper_res : n;
            if (end <= i) end = i + 1;
        }

        int j = i;
        while (j < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + j, vl);
            vfloat32m1_t vy = __riscv_vfmul_vf_f32m1(vx, scale, vl);
            __riscv_vse32_v_f32m1(y + j, vy, vl);
            j += (int)vl;
        }

        i = end;
    }
}

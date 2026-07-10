/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7266
 * Dataset record id: teacher::codenet_4d0c185a4767a96e_simple_seed::grounded_direct_v1
 * sample_id: codenet_4d0c185a4767a96e_simple_seed
 * split: test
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
double codenet_simple_seed_fp_v1(int n, const long long *restrict t, const float *restrict v, float *restrict z, long long z_len)
{
    long long to = 0;
    long long id = 0;

    for (long long i = 0; i < z_len; ++i) z[i] = 0.0f;

    for (int i = 0; i < n; ++i) {
        to += t[i];

        {
            float zi = z[id];
            float vi = v[i];
            z[id] = (zi < vi) ? zi : vi;
        }

        for (id++; id <= to; id++) {
            float prev = z[id - 1] + 1.0f;
            float vi = v[i];
            z[id] = (prev < vi) ? prev : vi;
        }
        id--;
    }

    long long mv = 0;
    double ans = 0.0;
    (void)mv;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(int n, const long long *restrict t, const float *restrict v, float *restrict z, long long z_len)
{
    const long long kMaxVL = 256;
    float offsets[256];
    for (long long k = 0; k < kMaxVL; ++k) offsets[k] = (float)(k + 1);

    for (long long i = 0; i < z_len; ) {
        size_t avl = (size_t)(z_len - i);
        if (avl > (size_t)kMaxVL) avl = (size_t)kMaxVL;
        size_t vl = __riscv_vsetvl_e32m1(avl);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(z + i, vzero, vl);
        i += (long long)vl;
    }

    long long to = 0;
    long long id = 0;

    for (int i = 0; i < n; ++i) {
        to += t[i];
        float vi = v[i];

        {
            float zi = z[id];
            z[id] = (zi < vi) ? zi : vi;
        }

        long long start = id + 1;
        long long end = to;
        if (start <= end) {
            float base = z[id];
            long long len = end - start + 1;

            long long ramp = 0;
            if (__builtin_isfinite(vi)) {
                float d = vi - base;
                if (d > 1.0f) {
                    float cd = __builtin_ceilf(d);
                    long long tmp = (long long)cd - 1;
                    if (tmp < 0) tmp = 0;
                    if (tmp > len) tmp = len;
                    ramp = tmp;
                }
            } else {
                if (vi == vi) {
                    if (vi > 0.0f) ramp = len;
                    else ramp = 0;
                } else {
                    ramp = 0;
                }
            }

            long long pos = 0;
            while (pos < ramp) {
                size_t avl = (size_t)(ramp - pos);
                if (avl > (size_t)kMaxVL) avl = (size_t)kMaxVL;
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vfloat32m1_t voff = __riscv_vle32_v_f32m1(offsets, vl);
                float base_shift = base + (float)pos;
                vfloat32m1_t vramp = __riscv_vfadd_vf_f32m1(voff, base_shift, vl);
                __riscv_vse32_v_f32m1(z + start + pos, vramp, vl);

                pos += (long long)vl;
            }

            while (pos < len) {
                size_t avl = (size_t)(len - pos);
                if (avl > (size_t)kMaxVL) avl = (size_t)kMaxVL;
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vfloat32m1_t vfill = __riscv_vfmv_v_f_f32m1(vi, vl);
                __riscv_vse32_v_f32m1(z + start + pos, vfill, vl);

                pos += (long long)vl;
            }

            id = to;
        }
    }

    long long mv = 0;
    double ans = 0.0;
    (void)mv;
    return ans;
}

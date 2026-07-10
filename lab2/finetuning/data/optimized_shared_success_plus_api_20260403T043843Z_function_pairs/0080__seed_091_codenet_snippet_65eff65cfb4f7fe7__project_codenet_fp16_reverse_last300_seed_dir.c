/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0080
 * Dataset record id: seed_091_codenet_snippet_65eff65cfb4f7fe7
 * sample_id: seed_091_codenet_snippet_65eff65cfb4f7fe7
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
long long seed_fn_091_codenet_snip(const _Float16 *restrict in, int n) {
    long long x = 0;
    for (int i = 0; i < n; i++) {
        float v = (float)in[i];
        if (v > 0.0f) {
            x += (long long)v;
        }
    }
    if (x <= 0) {
        x = (long long)(float)in[0];
    }
    if (x < 0) {
        x = -x;
    }
    if (x <= 0) {
        x = 1;
    }

    long long y = x;
    long long ret = x;
    float mn = 3.4e38f;
    long long p10 = 1;

    while (x >= 10) {
        int z = (int)(x % 10);
        while (z < 9) {
            z++;
            y += p10;
        }

        long long t = y;
        int s = 0;
        while (t > 0) {
            s += (int)(t % 10);
            t /= 10;
        }
        if (s == 0) {
            s = 1;
        }

        float now = (float)y / (float)s;
        if (now < mn) {
            mn = now;
            ret = y;
        }

        x /= 10;
        p10 *= 10;
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_091_codenet_snip(const _Float16 *restrict in, int n)
{
    long long x = 0;
    if (n > 0) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)n);
        size_t n_vec = ((size_t)n / vl) * vl;

        vint64m4_t vsum = __riscv_vmv_v_x_i64m4(0, vl);
        vint64m4_t vzero = __riscv_vmv_v_x_i64m4(0, vl);

        int i = 0;
        for (; (size_t)i < n_vec; i += (int)vl) {
            vfloat16m1_t hin = __riscv_vle16_v_f16m1(in + i, vl);
            vfloat32m2_t vf = __riscv_vfwcvt_f_f_v_f32m2(hin, vl);
            vbool16_t mpos = __riscv_vmfgt_vf_f32m2_b16(vf, 0.0f, vl);

            vint64m4_t add = __riscv_vfwcvt_rtz_x_f_v_i64m4(vf, vl);
            add = __riscv_vmerge_vvm_i64m4(vzero, add, mpos, vl);
            vsum = __riscv_vadd_vv_i64m4(vsum, add, vl);
        }

        vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m4_i64m1(vsum, v0, vl);
        x = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

        for (; i < n; i++) {
            float v = (float)in[i];
            if (v > 0.0f) {
                x += (long long)v;
            }
        }
    }
    if (x <= 0) {
        x = (long long)(float)in[0];
    }
    if (x < 0) {
        x = -x;
    }
    if (x <= 0) {
        x = 1;
    }

    long long y = x;
    long long ret = x;
    float mn = 3.4e38f;
    long long p10 = 1;

    while (x >= 10) {
        int z = (int)(x % 10);
        while (z < 9) {
            z++;
            y += p10;
        }

        long long t = y;
        int s = 0;
        while (t > 0) {
            s += (int)(t % 10);
            t /= 10;
        }
        if (s == 0) {
            s = 1;
        }

        float now = (float)y / (float)s;
        if (now < mn) {
            mn = now;
            ret = y;
        }

        x /= 10;
        p10 *= 10;
    }

    return ret;
}

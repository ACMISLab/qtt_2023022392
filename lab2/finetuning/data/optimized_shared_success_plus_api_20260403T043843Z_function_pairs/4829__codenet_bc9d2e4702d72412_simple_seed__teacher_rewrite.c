/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4829
 * Dataset record id: teacher::codenet_bc9d2e4702d72412_simple_seed::grounded_direct_v1
 * sample_id: codenet_bc9d2e4702d72412_simple_seed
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
double codenet_simple_seed_fp_v1(float *restrict out, int n, int k) {
    if (n <= 0) return 0.0;

    double p = 0.0;
    const double inv_n = 1.0 / (double)n;

    for (int i = 1; i < n + 1; ++i) {
        int now = i;
        double nowp = inv_n;
        while (now < k) {
            now *= 2;
            nowp *= 0.5;
        }
        p += nowp;
        out[i - 1] = (float)nowp;
    }

    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(float *restrict out, int n, int k)
{
    if (n <= 0) return 0.0;

    double p = 0.0;
    const double inv_n = 1.0 / (double)n;

    if (k <= 1) {
        const float fout = (float)inv_n;
        int idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
            vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(fout, vl);
            __riscv_vse32_v_f32m1(out + idx, vout, vl);
            for (size_t t = 0; t < vl; ++t) p += inv_n;
            idx += (int)vl;
        }
        return p;
    }

    unsigned int kk = (unsigned int)(k - 1);
    int max_t = 0;
    while (kk) {
        kk >>= 1;
        ++max_t;
    }

    for (int t = max_t; t >= 1; --t) {
        uint64_t pow2t = 1ull << (unsigned)t;
        int i_min = (int)(((uint64_t)k + pow2t - 1ull) >> (unsigned)t);
        int i_max = (int)(((uint64_t)(k - 1)) >> (unsigned)(t - 1));
        if (i_min < 1) i_min = 1;
        if (i_max > n) i_max = n;
        if (i_min >= k) continue;
        if (i_max >= k) i_max = k - 1;
        if (i_min > i_max) continue;

        double nowp = inv_n;
        for (int s = 0; s < t; ++s) nowp *= 0.5;
        const float fout = (float)nowp;

        int base = i_min - 1;
        int len = i_max - i_min + 1;
        int off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(fout, vl);
            __riscv_vse32_v_f32m1(out + base + off, vout, vl);
            off += (int)vl;
        }

        for (int i = i_min; i <= i_max; ++i) p += nowp;
    }

    if (k <= n) {
        const double nowp = inv_n;
        const float fout = (float)nowp;

        int base = k - 1;
        int len = n - k + 1;
        int off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(fout, vl);
            __riscv_vse32_v_f32m1(out + base + off, vout, vl);
            off += (int)vl;
        }

        for (int i = k; i <= n; ++i) p += nowp;
    }

    return p;
}

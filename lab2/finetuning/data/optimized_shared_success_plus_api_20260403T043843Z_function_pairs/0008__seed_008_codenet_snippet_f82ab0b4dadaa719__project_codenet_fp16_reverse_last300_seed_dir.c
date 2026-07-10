/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0008
 * Dataset record id: seed_008_codenet_snippet_f82ab0b4dadaa719
 * sample_id: seed_008_codenet_snippet_f82ab0b4dadaa719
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
long long seed_fn_008_codenet_snip(const _Float16 *restrict a, int n, long long x, _Float16 *restrict cur) {
    long long ans;
    int sh;
    int i;
    for (i = 0; i < n; ++i) {
        float v = (float)a[i];
        cur[i] = (_Float16)v;
    }
    ans = 9223372036854775807LL;
    for (sh = 0; sh < n; ++sh) {
        long long nn = (long long)sh * x;
        for (i = 0; i < n; ++i) {
            int idx = i - sh;
            float cv = (float)cur[i];
            float av;
            while (idx < 0) idx += n;
            av = (float)a[idx % n];
            if (av < cv) cv = av;
            cur[i] = (_Float16)cv;
            nn += (long long)cv;
        }
        if (nn < ans) ans = nn;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_008_codenet_snip(const _Float16 *restrict a, int n, long long x, _Float16 *restrict cur) {
    if (n <= 0) return 9223372036854775807LL;

    size_t n_sz = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e16m1(n_sz);

    // Initialize cur[i] = (_Float16)(float)a[i]
    for (size_t i = 0; i < n_sz;) {
        size_t vl = __riscv_vsetvl_e16m1(n_sz - i);
        vfloat16m1_t a16 = __riscv_vle16_v_f16m1(a + i, vl);
        vfloat32m2_t a32 = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);
        vfloat16m1_t c16 = __riscv_vfncvt_f_f_w_f16m1(a32, vl);
        __riscv_vse16_v_f16m1(cur + i, c16, vl);
        i += vl;
    }

    long long ans = 9223372036854775807LL;
    for (int sh = 0; sh < n; ++sh) {
        long long nn = (long long)sh * x;
        vint64m4_t acc = __riscv_vmv_v_x_i64m4(0, vlmax);

        size_t sh_sz = (size_t)sh;

        // i in [sh, n): idx = i - sh
        for (size_t i = sh_sz; i < n_sz;) {
            size_t vl = __riscv_vsetvl_e16m1(n_sz - i);

            vfloat16m1_t c16 = __riscv_vle16_v_f16m1(cur + i, vl);
            vfloat16m1_t a16 = __riscv_vle16_v_f16m1(a + (i - sh_sz), vl);
            vfloat32m2_t c32 = __riscv_vfwcvt_f_f_v_f32m2(c16, vl);
            vfloat32m2_t a32 = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);

            // if (a < c) c = a;  (ties/NaNs keep c)
            vbool16_t lt = __riscv_vmflt_vv_f32m2_b16(a32, c32, vl);
            vfloat32m2_t out32 = __riscv_vmerge_vvm_f32m2(c32, a32, lt, vl);
            vfloat16m1_t out16 = __riscv_vfncvt_f_f_w_f16m1(out32, vl);
            __riscv_vse16_v_f16m1(cur + i, out16, vl);

            vfloat64m4_t out64 = __riscv_vfwcvt_f_f_v_f64m4(out32, vl);
            vint64m4_t inc = __riscv_vfcvt_rtz_x_f_v_i64m4(out64, vl);
            acc = __riscv_vadd_vv_i64m4(acc, inc, vl);

            i += vl;
        }

        // i in [0, sh): idx = i - sh + n
        size_t base = n_sz - sh_sz;
        for (size_t i = 0; i < sh_sz;) {
            size_t vl = __riscv_vsetvl_e16m1(sh_sz - i);

            vfloat16m1_t c16 = __riscv_vle16_v_f16m1(cur + i, vl);
            vfloat16m1_t a16 = __riscv_vle16_v_f16m1(a + (base + i), vl);
            vfloat32m2_t c32 = __riscv_vfwcvt_f_f_v_f32m2(c16, vl);
            vfloat32m2_t a32 = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);

            vbool16_t lt = __riscv_vmflt_vv_f32m2_b16(a32, c32, vl);
            vfloat32m2_t out32 = __riscv_vmerge_vvm_f32m2(c32, a32, lt, vl);
            vfloat16m1_t out16 = __riscv_vfncvt_f_f_w_f16m1(out32, vl);
            __riscv_vse16_v_f16m1(cur + i, out16, vl);

            vfloat64m4_t out64 = __riscv_vfwcvt_f_f_v_f64m4(out32, vl);
            vint64m4_t inc = __riscv_vfcvt_rtz_x_f_v_i64m4(out64, vl);
            acc = __riscv_vadd_vv_i64m4(acc, inc, vl);

            i += vl;
        }

        vint64m1_t red =
            __riscv_vredsum_vs_i64m4_i64m1(acc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        nn += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        if (nn < ans) ans = nn;
    }

    return ans;
}

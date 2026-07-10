/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0007
 * Dataset record id: seed_007_codenet_snippet_097f8e0273f0b134
 * sample_id: seed_007_codenet_snippet_097f8e0273f0b134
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
long long seed_fn_007_codenet_snip(const _Float16 *restrict a, int n, long long x, _Float16 *restrict b) {
    long long ans = 0;
    int i;
    int j;
    for (i = 0; i < n; i++) {
        float av = (float)a[i];
        b[i] = (_Float16)av;
        ans += (long long)av;
    }
    for (i = 1; i < n; i++) {
        for (j = 0; j < n; j++) {
            int idx = j - i;
            if (idx < 0) idx += n;
            float bv = (float)b[j];
            float av = (float)a[idx];
            float mv = bv < av ? bv : av;
            b[j] = (_Float16)mv;
        }
        {
            long long sum = (long long)i * x;
            for (j = 0; j < n; j++) {
                sum += (long long)((float)b[j]);
            }
            if (sum < ans) ans = sum;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_007_codenet_snip(const _Float16 *restrict a, int n, long long x, _Float16 *restrict b) {
    if (n <= 0) return 0;

    size_t n_sz = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e16m1(n_sz);

    // Initialize: b[i] = (_Float16)(float)a[i], ans = sum (long long)(float)a[i].
    vint64m4_t acc0 = __riscv_vmv_v_x_i64m4(0, vlmax);
    for (size_t i = 0; i < n_sz;) {
        size_t vl = __riscv_vsetvl_e16m1(n_sz - i);

        vfloat16m1_t a16 = __riscv_vle16_v_f16m1(a + i, vl);
        vfloat32m2_t a32 = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);
        vfloat16m1_t b16 = __riscv_vfncvt_f_f_w_f16m1(a32, vl);
        __riscv_vse16_v_f16m1(b + i, b16, vl);

        vfloat64m4_t a64 = __riscv_vfwcvt_f_f_v_f64m4(a32, vl);
        vint64m4_t inc = __riscv_vfcvt_rtz_x_f_v_i64m4(a64, vl);
        acc0 = __riscv_vadd_vv_i64m4(acc0, inc, vl);

        i += vl;
    }
    vint64m1_t red0 =
        __riscv_vredsum_vs_i64m4_i64m1(acc0, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    long long ans = (long long)__riscv_vmv_x_s_i64m1_i64(red0);

    for (int shift = 1; shift < n; shift++) {
        long long sum = (long long)shift * x;
        vint64m4_t acc = __riscv_vmv_v_x_i64m4(0, vlmax);

        size_t sh = (size_t)shift;

        // j in [shift, n): idx = j - shift
        for (size_t j = sh; j < n_sz;) {
            size_t vl = __riscv_vsetvl_e16m1(n_sz - j);

            vfloat16m1_t b16 = __riscv_vle16_v_f16m1(b + j, vl);
            vfloat16m1_t a16 = __riscv_vle16_v_f16m1(a + (j - sh), vl);
            vfloat32m2_t b32 = __riscv_vfwcvt_f_f_v_f32m2(b16, vl);
            vfloat32m2_t a32 = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);

            // mv = (b < a) ? b : a  (ties/NaNs choose a)
            vbool16_t lt = __riscv_vmflt_vv_f32m2_b16(b32, a32, vl);
            vfloat32m2_t mv32 = __riscv_vmerge_vvm_f32m2(a32, b32, lt, vl);
            vfloat16m1_t mv16 = __riscv_vfncvt_f_f_w_f16m1(mv32, vl);
            __riscv_vse16_v_f16m1(b + j, mv16, vl);

            vfloat64m4_t mv64 = __riscv_vfwcvt_f_f_v_f64m4(mv32, vl);
            vint64m4_t inc = __riscv_vfcvt_rtz_x_f_v_i64m4(mv64, vl);
            acc = __riscv_vadd_vv_i64m4(acc, inc, vl);

            j += vl;
        }

        // j in [0, shift): idx = j - shift + n
        size_t base = n_sz - sh;
        for (size_t j = 0; j < sh;) {
            size_t vl = __riscv_vsetvl_e16m1(sh - j);

            vfloat16m1_t b16 = __riscv_vle16_v_f16m1(b + j, vl);
            vfloat16m1_t a16 = __riscv_vle16_v_f16m1(a + (base + j), vl);
            vfloat32m2_t b32 = __riscv_vfwcvt_f_f_v_f32m2(b16, vl);
            vfloat32m2_t a32 = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);

            vbool16_t lt = __riscv_vmflt_vv_f32m2_b16(b32, a32, vl);
            vfloat32m2_t mv32 = __riscv_vmerge_vvm_f32m2(a32, b32, lt, vl);
            vfloat16m1_t mv16 = __riscv_vfncvt_f_f_w_f16m1(mv32, vl);
            __riscv_vse16_v_f16m1(b + j, mv16, vl);

            vfloat64m4_t mv64 = __riscv_vfwcvt_f_f_v_f64m4(mv32, vl);
            vint64m4_t inc = __riscv_vfcvt_rtz_x_f_v_i64m4(mv64, vl);
            acc = __riscv_vadd_vv_i64m4(acc, inc, vl);

            j += vl;
        }

        vint64m1_t red =
            __riscv_vredsum_vs_i64m4_i64m1(acc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        sum += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        if (sum < ans) ans = sum;
    }

    return ans;
}

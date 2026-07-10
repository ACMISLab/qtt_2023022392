/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0263
 * Dataset record id: seed_282_codenet_snippet_0dc30a6968d612c0
 * sample_id: seed_282_codenet_snippet_0dc30a6968d612c0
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
int seed_fn_282_codenet_snip(const _Float16 *restrict A, int N, long long K, float x)
{
    long long sum = 0;
    for (int i = 0; i < N; i++) {
        float t = (float)A[i] / x - 1.0f;
        long long c = (long long)t;
        if ((float)c < t) {
            c++;
        }
        sum += c;
    }
    if (K >= sum) {
        return 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_282_codenet_snip(const _Float16 *restrict A, int N, long long K, float x)
{
    long long sum = 0;

    int i = 0;
    size_t vl = __riscv_vsetvl_e16m1((size_t)N);
    size_t n_vec = ((size_t)N / vl) * vl;

    vint64m4_t vsum = __riscv_vmv_v_x_i64m4(0, vl);

    for (; (size_t)i < n_vec; i += (int)vl) {
        vfloat16m1_t v16 = __riscv_vle16_v_f16m1(A + i, vl);
        vfloat32m2_t v32 = __riscv_vfwcvt_f_f_v_f32m2(v16, vl);
        vfloat32m2_t t = __riscv_vfsub_vf_f32m2(__riscv_vfdiv_vf_f32m2(v32, x, vl), 1.0f, vl);

        vint64m4_t c = __riscv_vfwcvt_rtz_x_f_v_i64m4(t, vl);
        vfloat32m2_t cf = __riscv_vfncvt_f_x_w_f32m2(c, vl);
        vbool16_t inc = __riscv_vmflt_vv_f32m2_b16(cf, t, vl);
        c = __riscv_vadd_vx_i64m4_m(inc, c, 1, vl);

        vsum = __riscv_vadd_vv_i64m4(vsum, c, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m4_i64m1(vsum, vzero, vl);
    sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    for (; i < N; i++) {
        float t = (float)A[i] / x - 1.0f;
        long long c = (long long)t;
        if ((float)c < t) {
            c++;
        }
        sum += c;
    }

    if (K >= sum) {
        return 1;
    }
    return 0;
}

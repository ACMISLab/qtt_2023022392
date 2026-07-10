/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0270
 * Dataset record id: seed_289_codenet_snippet_21db5df6c16ba963
 * sample_id: seed_289_codenet_snippet_21db5df6c16ba963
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
int seed_fn_289_codenet_snip(const _Float16 *restrict a, int N, long long K, float x)
{
    long long cnt = 0;
    for (int i = 1; i <= N; i++) {
        float t = (float)a[i] / x;
        long long c = (long long)t;
        if ((float)c < t) {
            c++;
        }
        cnt += c - 1;
    }
    return cnt <= K;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_289_codenet_snip(const _Float16 *restrict a, int N, long long K, float x)
{
    if (N <= 0) {
        return 0 <= K;
    }

    const _Float16 *base = a + 1;
    size_t n = (size_t)N;
    size_t i = 0;

    size_t vlmax = __riscv_vsetvl_e16m1(n);
    vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1(n - i);

        vfloat16m1_t v16 = __riscv_vle16_v_f16m1(base + i, vl);
        vfloat32m2_t v32 = __riscv_vfwcvt_f_f_v_f32m2(v16, vl);
        vfloat32m2_t t32 = __riscv_vfdiv_vf_f32m2(v32, x, vl);
        vfloat64m4_t t64 = __riscv_vfwcvt_f_f_v_f64m4(t32, vl);

        vint64m4_t c64 = __riscv_vfcvt_rtz_x_f_v_i64m4(t64, vl);
        vfloat64m4_t cf64 = __riscv_vfcvt_f_x_v_f64m4(c64, vl);
        vbool16_t inc = __riscv_vmflt_vv_f64m4_b16(cf64, t64, vl);
        c64 = __riscv_vadd_vx_i64m4_m(inc, c64, 1, vl);
        vint64m4_t contrib = __riscv_vsub_vx_i64m4(c64, 1, vl);
        vacc = __riscv_vadd_vv_i64m4(vacc, contrib, vl);

        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m4_i64m1(vacc, vzero, vlmax);
    long long cnt = __riscv_vmv_x_s_i64m1_i64(vsum);
    return cnt <= K;
}

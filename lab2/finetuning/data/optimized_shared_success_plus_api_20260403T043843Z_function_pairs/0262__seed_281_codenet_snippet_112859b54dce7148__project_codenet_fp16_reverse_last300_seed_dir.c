/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0262
 * Dataset record id: seed_281_codenet_snippet_112859b54dce7148
 * sample_id: seed_281_codenet_snippet_112859b54dce7148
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
int seed_fn_281_codenet_snip(const _Float16 *restrict a, int n, float m, long k)
{
    long cnt = 0;
    for (int i = 0; i < n; i++) {
        float v = (float)a[i];
        long q = (long)(v / m);
        cnt += q;
        if ((float)q * m == v) {
            cnt--;
        }
    }
    return cnt <= k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_281_codenet_snip(const _Float16 *restrict a, int n, float m, long k)
{
    long cnt = 0;

    int i = 0;
    size_t vl = __riscv_vsetvl_e16m1((size_t)n);
    size_t n_vec = ((size_t)n / vl) * vl;

    vint64m4_t vsum = __riscv_vmv_v_x_i64m4(0, vl);

    for (; (size_t)i < n_vec; i += (int)vl) {
        vfloat16m1_t va = __riscv_vle16_v_f16m1(a + i, vl);
        vfloat32m2_t vf = __riscv_vfwcvt_f_f_v_f32m2(va, vl);
        vfloat32m2_t vdiv = __riscv_vfdiv_vf_f32m2(vf, m, vl);

        vint64m4_t vq = __riscv_vfwcvt_rtz_x_f_v_i64m4(vdiv, vl);
        vfloat32m2_t vqf = __riscv_vfncvt_f_x_w_f32m2(vq, vl);
        vfloat32m2_t vprod = __riscv_vfmul_vf_f32m2(vqf, m, vl);
        vbool16_t is_exact = __riscv_vmfeq_vv_f32m2_b16(vprod, vf, vl);

        vq = __riscv_vadd_vx_i64m4_m(is_exact, vq, -1, vl);
        vsum = __riscv_vadd_vv_i64m4(vsum, vq, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m4_i64m1(vsum, vzero, vl);
    cnt = (long)__riscv_vmv_x_s_i64m1_i64(vred);

    for (; i < n; i++) {
        float v = (float)a[i];
        long q = (long)(v / m);
        cnt += q;
        if ((float)q * m == v) {
            cnt--;
        }
    }

    return cnt <= k;
}

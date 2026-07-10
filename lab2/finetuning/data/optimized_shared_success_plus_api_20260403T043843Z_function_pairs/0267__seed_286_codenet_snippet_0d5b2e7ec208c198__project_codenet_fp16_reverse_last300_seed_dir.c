/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0267
 * Dataset record id: seed_286_codenet_snippet_0d5b2e7ec208c198
 * sample_id: seed_286_codenet_snippet_0d5b2e7ec208c198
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
long long seed_fn_286_codenet_snip(const _Float16 *restrict v, long long n, long long val)
{
    long long r = 0;
    for (long long i = 0; i < n; i++) {
        float t = (float)v[i] / (float)val;
        long long k = (long long)t;
        if ((float)k < t) {
            k++;
        }
        k -= 1;
        if (k < 0) {
            k = 0;
        }
        r += k;
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_286_codenet_snip(const _Float16 *restrict v, long long n, long long val)
{
    if (n <= 0) {
        return 0;
    }

    const float fval = (float)val;

    long long i = 0;
    size_t vl = __riscv_vsetvl_e16m1((size_t)n);
    const size_t vlmax = vl;

    vint64m4_t vsum = __riscv_vmv_v_x_i64m4(0, vlmax);

    for (; i < n; i += (long long)vl) {
        vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t vh = __riscv_vle16_v_f16m1(&v[i], vl);
        vfloat32m2_t vf = __riscv_vfwcvt_f_f_v_f32m2(vh, vl);
        vfloat32m2_t vt = __riscv_vfdiv_vf_f32m2(vf, fval, vl);

        vint64m4_t vk = __riscv_vfwcvt_x_f_v_i64m4(vt, vl);
        vfloat32m2_t vkf = __riscv_vfncvt_f_x_w_f32m2(vk, vl);

        vbool16_t minc = __riscv_vmflt_vv_f32m2_b16(vkf, vt, vl);
        vk = __riscv_vadd_vx_i64m4_m(minc, vk, 1, vl);

        vk = __riscv_vsub_vx_i64m4(vk, 1, vl);
        vk = __riscv_vmax_vx_i64m4(vk, 0, vl);

        vsum = __riscv_vadd_vv_i64m4(vsum, vk, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m4_i64m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(vred);
}

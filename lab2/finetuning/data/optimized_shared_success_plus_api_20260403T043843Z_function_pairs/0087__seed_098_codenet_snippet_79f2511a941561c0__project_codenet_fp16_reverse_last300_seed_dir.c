/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0087
 * Dataset record id: seed_098_codenet_snippet_79f2511a941561c0
 * sample_id: seed_098_codenet_snippet_79f2511a941561c0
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
double seed_fn_098_codenet_snip(const _Float16 *restrict in, int n) {
    float x = (n > 0) ? (float)in[0] : 0.0f;
    if (x < 1.0f) {
        x = (float)((n > 0) ? n : 1);
    }

    double sum = 0.0;
    int upper = (int)(x + 1.0f);
    for (int i = 1; i < upper; i++) {
        float w = (n > 0) ? (float)in[(i - 1) % n] : 0.0f;
        sum += (double)i * (1.0 / (double)x) + 0.1 * (double)w;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_098_codenet_snip(const _Float16 *restrict in, int n) {
    float x = (n > 0) ? (float)in[0] : 0.0f;
    if (x < 1.0f) {
        x = (float)((n > 0) ? n : 1);
    }

    int upper = (int)(x + 1.0f);
    if (upper <= 1) {
        return 0.0;
    }

    const double inv_x = 1.0 / (double)x;
    const int count = upper - 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    int i = 1;
    while (i < upper) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(upper - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vfloat32m1_t vi_f32 = __riscv_vfcvt_f_xu_v_f32m1(vi, vl);
        vfloat64m2_t vi_f64 = __riscv_vfwcvt_f_f_v_f64m2(vi_f32, vl);
        vl = __riscv_vsetvl_e64m2(vl);
        vfloat64m2_t vterm = __riscv_vfmul_vf_f64m2(vi_f64, inv_x, vl);

        if (n > 0) {
            vuint32m1_t vj = __riscv_vsub_vx_u32m1(vi, 1, vl);
            vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vj, (uint32_t)n, vl);
            vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(vmod, 1, vl);
            vfloat16mf2_t w16 = __riscv_vluxei32_v_f16mf2(in, vbytes, vl);
            vfloat32m1_t w32 = __riscv_vfwcvt_f_f_v_f32m1(w16, vl);
            vfloat64m2_t w64 = __riscv_vfwcvt_f_f_v_f64m2(w32, vl);
            vfloat64m2_t wadd = __riscv_vfmul_vf_f64m2(w64, 0.1, vl);
            vterm = __riscv_vfadd_vv_f64m2(vterm, wadd, vl);
        }

        vacc = __riscv_vfadd_vv_f64m2(vacc, vterm, vl);
        i += (int)vl;
    }

    vfloat64m1_t red = __riscv_vfredosum_vs_f64m2_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}

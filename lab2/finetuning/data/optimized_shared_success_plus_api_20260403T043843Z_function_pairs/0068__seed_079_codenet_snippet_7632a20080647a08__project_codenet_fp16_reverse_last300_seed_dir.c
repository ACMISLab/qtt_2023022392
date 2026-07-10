/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0068
 * Dataset record id: seed_079_codenet_snippet_7632a20080647a08
 * sample_id: seed_079_codenet_snippet_7632a20080647a08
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
double seed_fn_079_codenet_snip(const _Float16 *restrict k, int n)
{
    double ret = 0.0;
    double place = 1.0;
    for (int i = n - 1; i >= 0; --i) {
        float ch = (float)k[i];
        float digit = ch - 48.0f;
        if (digit < 0.0f) {
            digit = 0.0f;
        }
        if (digit > 9.0f) {
            digit = 9.0f;
        }
        ret += (double)digit * place;
        place *= 10.0;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_079_codenet_snip(const _Float16 *restrict k, int n)
{
    if (n <= 0) return 0.0;

    size_t n_sz = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e64m4(n_sz);

    // lane_factors[i] = 10^i, i in [0, vlmax)
    double lane_factors[vlmax];
    lane_factors[0] = 1.0;
    for (size_t i = 1; i < vlmax; ++i) {
        lane_factors[i] = lane_factors[i - 1] * 10.0;
    }

    vfloat64m4_t vsum = __riscv_vfmv_v_f_f64m4(0.0, vlmax);
    double base_place = 1.0;

    size_t pos = 0;
    while (pos < n_sz) {
        size_t rem = n_sz - pos;
        size_t vl = __riscv_vsetvl_e16m1(rem);

        // Load forward chunk then reverse within the vector: k[n-1-pos], k[n-2-pos], ...
        size_t start = n_sz - pos - vl;
        vfloat16m1_t v16 = __riscv_vle16_v_f16m1(k + start, vl);
        vfloat32m2_t v32 = __riscv_vfwcvt_f_f_v_f32m2(v16, vl);

        vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
        vuint32m2_t last = __riscv_vmv_v_x_u32m2((unsigned)(vl - 1), vl);
        vuint32m2_t rev = __riscv_vsub_vv_u32m2(last, vid, vl);
        v32 = __riscv_vrgather_vv_f32m2(v32, rev, vl);

        vfloat32m2_t digit = __riscv_vfsub_vf_f32m2(v32, 48.0f, vl);
        vfloat32m2_t vzero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vbool16_t m_neg = __riscv_vmflt_vf_f32m2_b16(digit, 0.0f, vl);
        digit = __riscv_vmerge_vvm_f32m2(digit, vzero, m_neg, vl);
        vfloat32m2_t vnine = __riscv_vfmv_v_f_f32m2(9.0f, vl);
        vbool16_t m_hi = __riscv_vmfgt_vf_f32m2_b16(digit, 9.0f, vl);
        digit = __riscv_vmerge_vvm_f32m2(digit, vnine, m_hi, vl);

        vfloat64m4_t digit64 = __riscv_vfwcvt_f_f_v_f64m4(digit, vl);

        vfloat64m4_t vfac = __riscv_vle64_v_f64m4(lane_factors, vl);
        vfloat64m4_t vplace = __riscv_vfmul_vf_f64m4(vfac, base_place, vl);

        vfloat64m4_t vprod = __riscv_vfmul_vv_f64m4(digit64, vplace, vl);
        vsum = __riscv_vfadd_vv_f64m4(vsum, vprod, vl);

        // base_place *= 10^vl
        base_place *= lane_factors[vl - 1] * 10.0;
        pos += vl;
    }

    size_t vlred = __riscv_vsetvl_e64m4(vlmax);
    vfloat64m1_t red =
        __riscv_vfredosum_vs_f64m4_f64m1(vsum, __riscv_vfmv_v_f_f64m1(0.0, 1), vlred);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}

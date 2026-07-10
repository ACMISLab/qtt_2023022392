/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0245
 * Dataset record id: seed_264_codenet_snippet_b6019519bb63b584
 * sample_id: seed_264_codenet_snippet_b6019519bb63b584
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
float seed_fn_264_codenet_snip(const _Float16 *restrict exp_acm, int N, int K, int *restrict max_i_out) {
    if (K <= 0 || N <= 0 || K > N) {
        if (max_i_out) {
            max_i_out[0] = -1;
        }
        return 0.0f;
    }
    float max_e = 0.0f;
    int max_i = -1;
    for (int i = K - 1; i < N; i++) {
        float r = (float)exp_acm[i + 1];
        float l = (float)exp_acm[i + 1 - K];
        float this_exp = r - l;
        if (this_exp > max_e) {
            max_i = i;
            max_e = this_exp;
        }
    }
    if (max_i_out) {
        max_i_out[0] = max_i;
    }
    return max_e * 0.5f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_264_codenet_snip(const _Float16 *restrict exp_acm, int N, int K, int *restrict max_i_out)
{
    if (K <= 0 || N <= 0 || K > N) {
        if (max_i_out) max_i_out[0] = -1;
        return 0.0f;
    }

    const int m = N - K + 1;
    const _Float16 *restrict left = exp_acm;
    const _Float16 *restrict right = exp_acm + K;

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)m);
    vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

    int idx = 0;
    while (idx < m) {
        size_t vl = __riscv_vsetvl_e16m2((size_t)(m - idx));
        vfloat16m2_t vr16 = __riscv_vle16_v_f16m2(right + idx, vl);
        vfloat16m2_t vl16 = __riscv_vle16_v_f16m2(left + idx, vl);
        vfloat32m4_t vr32 = __riscv_vfwcvt_f_f_v_f32m4(vr16, vl);
        vfloat32m4_t vl32 = __riscv_vfwcvt_f_f_v_f32m4(vl16, vl);
        vl = __riscv_vsetvl_e32m4(vl);
        vfloat32m4_t vdiff = __riscv_vfsub_vv_f32m4(vr32, vl32, vl);
        vmax = __riscv_vfmax_vv_f32m4(vmax, vdiff, vl);
        idx += (int)vl;
    }

    const vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const vfloat32m1_t red = __riscv_vfredmax_vs_f32m4_f32m1(vmax, v0, vlmax);
    const float max_e = __riscv_vfmv_f_s_f32m1_f32(red);

    int max_i = -1;
    if (max_e > 0.0f) {
        idx = 0;
        while (idx < m) {
            size_t vl = __riscv_vsetvl_e16m2((size_t)(m - idx));
            vfloat16m2_t vr16 = __riscv_vle16_v_f16m2(right + idx, vl);
            vfloat16m2_t vl16 = __riscv_vle16_v_f16m2(left + idx, vl);
            vfloat32m4_t vr32 = __riscv_vfwcvt_f_f_v_f32m4(vr16, vl);
            vfloat32m4_t vl32 = __riscv_vfwcvt_f_f_v_f32m4(vl16, vl);
            vl = __riscv_vsetvl_e32m4(vl);
            vfloat32m4_t vdiff = __riscv_vfsub_vv_f32m4(vr32, vl32, vl);
            vbool8_t meq = __riscv_vmfeq_vf_f32m4_b8(vdiff, max_e, vl);
            long first = __riscv_vfirst_m_b8(meq, vl);
            if (first >= 0) {
                max_i = (K - 1) + idx + (int)first;
                break;
            }
            idx += (int)vl;
        }
    }

    if (max_i_out) max_i_out[0] = max_i;
    return max_e * 0.5f;
}

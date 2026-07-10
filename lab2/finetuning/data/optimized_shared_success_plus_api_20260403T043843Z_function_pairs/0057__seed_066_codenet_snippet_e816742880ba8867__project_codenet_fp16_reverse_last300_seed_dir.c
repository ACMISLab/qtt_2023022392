/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0057
 * Dataset record id: seed_066_codenet_snippet_e816742880ba8867
 * sample_id: seed_066_codenet_snippet_e816742880ba8867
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
int seed_fn_066_codenet_snip(const _Float16 *restrict t, const _Float16 *restrict v, int n, _Float16 nv_h, _Float16 tm_h) {
    float nv = (float)nv_h;
    float tm = (float)tm_h;
    float st = 0.0f;
    for (int i = 0; i <= n; ++i) {
        float bef = st;
        float ti = (float)t[i];
        st += ti;
        if (tm > st) {
            continue;
        }
        float vp = (float)v[i];
        if (nv <= vp) {
            continue;
        }
        float inter = bef - tm;
        if (inter < 0.0f) {
            return 0;
        }
        if (nv - vp > inter) {
            return 0;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_066_codenet_snip(const _Float16 *restrict t, const _Float16 *restrict v, int n, _Float16 nv_h, _Float16 tm_h) {
    float nv = (float)nv_h;
    float tm = (float)tm_h;

    if (n < 0) {
        return 1;
    }

    float st = 0.0f;
    size_t len = (size_t)n + 1u;
    size_t i = 0;
    const float thresh = nv + tm;

    while (i < len) {
        size_t vl = __riscv_vsetvl_e16mf2(len - i);

        vfloat16mf2_t t16 = __riscv_vle16_v_f16mf2(t + i, vl);
        vfloat16mf2_t v16 = __riscv_vle16_v_f16mf2(v + i, vl);

        vfloat32m1_t ti = __riscv_vfwcvt_f_f_v_f32m1(t16, vl);
        vfloat32m1_t vp = __riscv_vfwcvt_f_f_v_f32m1(v16, vl);

        vfloat32m1_t scan = ti;
        vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (size_t step = 1; step < vl; step <<= 1) {
            vfloat32m1_t shifted = __riscv_vslideup_vx_f32m1(zero, scan, step, vl);
            scan = __riscv_vfadd_vv_f32m1(scan, shifted, vl);
        }

        vfloat32m1_t stv = __riscv_vfadd_vf_f32m1(scan, st, vl);
        vfloat32m1_t bef = __riscv_vfsub_vv_f32m1(stv, ti, vl);

        vbool32_t m_st = __riscv_vmfge_vf_f32m1_b32(stv, tm, vl);
        vbool32_t m_vp = __riscv_vmflt_vf_f32m1_b32(vp, nv, vl);
        vbool32_t active = __riscv_vmand_mm_b32(m_st, m_vp, vl);

        vbool32_t m_bef_lt = __riscv_vmflt_vf_f32m1_b32(bef, tm, vl);
        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(vp, bef, vl);
        vbool32_t m_sum_lt = __riscv_vmflt_vf_f32m1_b32(sum, thresh, vl);

        vbool32_t fail = __riscv_vmand_mm_b32(active, __riscv_vmor_mm_b32(m_bef_lt, m_sum_lt, vl), vl);
        if (__riscv_vfirst_m_b32(fail, vl) >= 0) {
            return 0;
        }

        vfloat32m1_t last = __riscv_vslidedown_vx_f32m1(scan, vl - 1, vl);
        st += __riscv_vfmv_f_s_f32m1_f32(last);
        i += vl;
    }

    return 1;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0053
 * Dataset record id: seed_062_codenet_snippet_35976ace91a7e181
 * sample_id: seed_062_codenet_snippet_35976ace91a7e181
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
float seed_fn_062_codenet_snip(const _Float16 *restrict xbuf, const _Float16 *restrict v, const _Float16 *restrict l, const _Float16 *restrict r, int N) {
    float x = (float)xbuf[0];
    float V = 2147483647.0f;
    for (int i = 0; i < N; ++i) {
        float vi = (float)v[i];
        float li = (float)l[i];
        float ri = (float)r[i];
        float cand;
        if (x < li) {
            cand = vi + li - x;
        } else if (x <= ri) {
            cand = vi;
        } else {
            cand = vi + x - ri;
        }
        if (cand < V) {
            V = cand;
        }
    }
    return V;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_062_codenet_snip(const _Float16 *restrict xbuf, const _Float16 *restrict v,
                              const _Float16 *restrict l, const _Float16 *restrict r, int N) {
    float x = (float)xbuf[0];
    float V = 2147483647.0f;

    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t vmin = __riscv_vfmv_v_f_f32m2(V, vlmax);

    int i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(N - i));

        vfloat16m1_t vv16 = __riscv_vle16_v_f16m1(v + i, vl);
        vfloat16m1_t vl16 = __riscv_vle16_v_f16m1(l + i, vl);
        vfloat16m1_t vr16 = __riscv_vle16_v_f16m1(r + i, vl);

        vfloat32m2_t vv32 = __riscv_vfwcvt_f_f_v_f32m2(vv16, vl);
        vfloat32m2_t vl32 = __riscv_vfwcvt_f_f_v_f32m2(vl16, vl);
        vfloat32m2_t vr32 = __riscv_vfwcvt_f_f_v_f32m2(vr16, vl);

        vfloat32m2_t vx = __riscv_vfmv_v_f_f32m2(x, vl);

        vbool16_t m_lt_l = __riscv_vmflt_vv_f32m2_b16(vx, vl32, vl);
        vbool16_t m_le_r = __riscv_vmfle_vv_f32m2_b16(vx, vr32, vl);

        vfloat32m2_t cand_c = __riscv_vfsub_vv_f32m2(vx, vr32, vl);
        cand_c = __riscv_vfadd_vv_f32m2(vv32, cand_c, vl);

        vfloat32m2_t cand_a = __riscv_vfsub_vv_f32m2(vl32, vx, vl);
        cand_a = __riscv_vfadd_vv_f32m2(vv32, cand_a, vl);

        vfloat32m2_t cand = cand_c;
        cand = __riscv_vmerge_vvm_f32m2(cand, vv32, m_le_r, vl);
        cand = __riscv_vmerge_vvm_f32m2(cand, cand_a, m_lt_l, vl);

        vbool16_t m_lt = __riscv_vmflt_vv_f32m2_b16(cand, vmin, vl);
        vmin = __riscv_vmerge_vvm_f32m2(vmin, cand, m_lt, vl);

        i += (int)vl;
    }

    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(V, 1);
    vfloat32m1_t red = __riscv_vfredmin_vs_f32m2_f32m1(vmin, vinit, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}

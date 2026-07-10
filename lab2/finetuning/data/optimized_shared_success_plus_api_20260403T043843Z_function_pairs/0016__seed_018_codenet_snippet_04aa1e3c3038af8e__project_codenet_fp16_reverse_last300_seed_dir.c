/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0016
 * Dataset record id: seed_018_codenet_snippet_04aa1e3c3038af8e
 * sample_id: seed_018_codenet_snippet_04aa1e3c3038af8e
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
void seed_fn_018_codenet_snip(const _Float16 *restrict c, const _Float16 *restrict d_in, float *restrict d)
{
    for (int i = 0; i < 4; ++i) {
        d[i] = (float)d_in[i];
    }
    for (int t = 0; t < 10; ++t) {
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                float ci = (float)c[i];
                float cj = (float)c[j];
                float base = d[i];
                if (ci <= cj) {
                    float cand = base + (cj - ci);
                    if (cand < d[j]) {
                        d[j] = cand;
                    }
                }
                if (cj == -ci) {
                    float cand = base + 1.0f;
                    if (cand < d[j]) {
                        d[j] = cand;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_018_codenet_snip(const _Float16 *restrict c, const _Float16 *restrict d_in, float *restrict d)
{
    size_t vl = __riscv_vsetvl_e16mf2(4);
    vfloat16mf2_t vc16 = __riscv_vle16_v_f16mf2(c, vl);
    vfloat16mf2_t vd16 = __riscv_vle16_v_f16mf2(d_in, vl);
    vfloat32m1_t vc = __riscv_vfwcvt_f_f_v_f32m1(vc16, vl);
    vfloat32m1_t vd = __riscv_vfwcvt_f_f_v_f32m1(vd16, vl);

    for (int t = 0; t < 10; ++t) {
        for (int i = 0; i < 4; ++i) {
            vfloat32m1_t vci_s = __riscv_vslidedown_vx_f32m1(vc, (size_t)i, vl);
            vfloat32m1_t vbase_s = __riscv_vslidedown_vx_f32m1(vd, (size_t)i, vl);
            float ci = __riscv_vfmv_f_s_f32m1_f32(vci_s);
            float base = __riscv_vfmv_f_s_f32m1_f32(vbase_s);

            vbool32_t m_ge = __riscv_vmfge_vf_f32m1_b32(vc, ci, vl);
            vfloat32m1_t vcand1 = __riscv_vfsub_vf_f32m1(vc, ci, vl);
            vcand1 = __riscv_vfadd_vf_f32m1(vcand1, base, vl);
            vbool32_t m_lt1 = __riscv_vmflt_vv_f32m1_b32(vcand1, vd, vl);
            vbool32_t m_up1 = __riscv_vmand_mm_b32(m_ge, m_lt1, vl);
            vd = __riscv_vmerge_vvm_f32m1(vd, vcand1, m_up1, vl);

            float neg_ci = -ci;
            float cand2 = base + 1.0f;
            vbool32_t m_eq = __riscv_vmfeq_vf_f32m1_b32(vc, neg_ci, vl);
            vbool32_t m_gt2 = __riscv_vmfgt_vf_f32m1_b32(vd, cand2, vl);
            vbool32_t m_up2 = __riscv_vmand_mm_b32(m_eq, m_gt2, vl);
            vfloat32m1_t vcand2 = __riscv_vfmv_v_f_f32m1(cand2, vl);
            vd = __riscv_vmerge_vvm_f32m1(vd, vcand2, m_up2, vl);
        }
    }
    __riscv_vse32_v_f32m1(d, vd, vl);
}

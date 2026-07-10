/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6972
 * Dataset record id: teacher::codenet_9a019efd91c8dc03_simple_seed::grounded_direct_v1
 * sample_id: codenet_9a019efd91c8dc03_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
void sugar_concentration_fp(int n, const float *water, const float *f, const float *e, float *ratio_out, float *sugar_out) {
    for (int i = 0; i < n; ++i) {
        float w = water[i];
        float feasible = f[i] - w;
        feasible = feasible > 0.0f ? feasible : 0.0f;
        float max_sugar = e[i];
        float sugar = max_sugar < feasible ? max_sugar : feasible;
        float sum = w + sugar;
        float ratio = sum > 0.0f ? 100.0f * sugar / sum : 0.0f;
        ratio_out[i] = ratio;
        sugar_out[i] = sugar;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sugar_concentration_fp(int n, const float *water, const float *f, const float *e, float *ratio_out, float *sugar_out)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vw = __riscv_vle32_v_f32m1(water + i, vl);
        vfloat32m1_t vf = __riscv_vle32_v_f32m1(f + i, vl);
        vfloat32m1_t ve = __riscv_vle32_v_f32m1(e + i, vl);

        vfloat32m1_t vfeasible = __riscv_vfsub_vv_f32m1(vf, vw, vl);
        vfeasible = __riscv_vfmax_vf_f32m1(vfeasible, 0.0f, vl);

        vfloat32m1_t vsugar = __riscv_vfmin_vv_f32m1(ve, vfeasible, vl);
        vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vw, vsugar, vl);

        vfloat32m1_t vratio = __riscv_vfdiv_vv_f32m1(vsugar, vsum, vl);
        vratio = __riscv_vfmul_vf_f32m1(vratio, 100.0f, vl);
        vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(vsum, 0.0f, vl);
        vratio = __riscv_vfmerge_vfm_f32m1(vratio, 0.0f, __riscv_vmnot_m_b32(mpos, vl), vl);

        __riscv_vse32_v_f32m1(sugar_out + i, vsugar, vl);
        __riscv_vse32_v_f32m1(ratio_out + i, vratio, vl);

        i += (int)vl;
    }
}

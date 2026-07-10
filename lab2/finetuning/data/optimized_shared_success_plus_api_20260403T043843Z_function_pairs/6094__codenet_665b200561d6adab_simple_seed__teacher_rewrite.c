/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6094
 * Dataset record id: teacher::codenet_665b200561d6adab_simple_seed::whitelist_strict_v1
 * sample_id: codenet_665b200561d6adab_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed(const float *restrict x, float *restrict out, int n)
{
    for (int idx = 0; idx < n; ++idx)
    {
        float xv = x[idx];
        float found = 0.0f;

        for (int i = 1; i <= 9; ++i)
        {
            float fi = (float)i;
            for (int j = 1; j <= 9; ++j)
            {
                float fj = (float)j;
                float cond = (((xv / fi) / fj) == 1.0f) ? 1.0f : 0.0f;
                found = (found + cond > 0.0f) ? 1.0f : 0.0f;
            }
        }

        out[idx] = found;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const float *restrict x, float *restrict out, int n)
{
    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + idx, vl);

        vfloat32m1_t vfound = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (int i = 1; i <= 9; ++i) {
            float fi = (float)i;
            vfloat32m1_t vdiv_i = __riscv_vfdiv_vf_f32m1(vx, fi, vl);
            for (int j = 1; j <= 9; ++j) {
                float fj = (float)j;
                vfloat32m1_t vdiv_j = __riscv_vfdiv_vf_f32m1(vdiv_i, fj, vl);
                vbool32_t m = __riscv_vmfeq_vf_f32m1_b32(vdiv_j, 1.0f, vl);
                vfound = __riscv_vfmerge_vfm_f32m1(vfound, 1.0f, m, vl);
            }
        }

        __riscv_vse32_v_f32m1(out + idx, vfound, vl);
        idx += (int)vl;
    }
}

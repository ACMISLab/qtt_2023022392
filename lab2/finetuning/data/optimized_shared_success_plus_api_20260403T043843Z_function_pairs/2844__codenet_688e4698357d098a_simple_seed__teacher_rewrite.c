/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2844
 * Dataset record id: teacher::codenet_688e4698357d098a_simple_seed::grounded_direct_v1
 * sample_id: codenet_688e4698357d098a_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict x, float *restrict out, int n)
{
    for (int k = 0; k < n; ++k) {
        float v = x[k];
        int found = 0;
        for (int i = 1; i <= 9; ++i) {
            float fi = (float)i;
            for (int j = 1; j <= 9; ++j) {
                float fj = (float)j;
                found |= (((v / fi) / fj) == 1.0f);
            }
        }
        out[k] = found ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict x, float *restrict out, int n)
{
    if (n <= 0) return;

    for (int k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + k, vl);
        vbool32_t mfound = __riscv_vmclr_m_b32(vl);

        for (int i = 1; i <= 9; ++i) {
            vfloat32m1_t v1 = __riscv_vfdiv_vf_f32m1(vx, (float)i, vl);
            for (int j = 1; j <= 9; ++j) {
                vfloat32m1_t v2 = __riscv_vfdiv_vf_f32m1(v1, (float)j, vl);
                vbool32_t meq = __riscv_vmfeq_vf_f32m1_b32(v2, 1.0f, vl);
                mfound = __riscv_vmor_mm_b32(mfound, meq, vl);
            }
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero, vone, mfound, vl);
        __riscv_vse32_v_f32m1(out + k, vout, vl);
        k += (int)vl;
    }
}

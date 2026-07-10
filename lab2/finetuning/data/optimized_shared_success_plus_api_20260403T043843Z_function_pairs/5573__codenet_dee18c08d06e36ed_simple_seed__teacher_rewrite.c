/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5573
 * Dataset record id: teacher::codenet_dee18c08d06e36ed_simple_seed::grounded_direct_v1
 * sample_id: codenet_dee18c08d06e36ed_simple_seed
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
float codenet_simple_seed_fp_v1(const float *restrict weights, int n, float sum, int num_trucks)
{
    float average = sum / (float)num_trucks;
    float p = -3.402823466e+38f;
    float tempP = 0.0f;

    for (int i = 0; i < n; ++i) {
        tempP += weights[i];
        if (tempP >= average) {
            p = (tempP > p) ? tempP : p;
            tempP = 0.0f;
        }
    }

    return (p > tempP) ? p : tempP;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float codenet_simple_seed_fp_v1(const float *restrict weights, int n, float sum, int num_trucks)
{
    float average = sum / (float)num_trucks;
    float p = -3.402823466e+38f;
    float tempP = 0.0f;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        if (vl == 0) break;

        vfloat32m1_t vw = __riscv_vle32_v_f32m1(weights + i, vl);

        vfloat32m1_t vps = vw;
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vfloat32m1_t vsh = __riscv_vslideup_vx_f32m1(vzero, vps, shift, vl);
            vps = __riscv_vfadd_vv_f32m1(vps, vsh, vl);
        }

        vps = __riscv_vfadd_vf_f32m1(vps, tempP, vl);
        vbool32_t m = __riscv_vmfge_vf_f32m1_b32(vps, average, vl);
        long first = __riscv_vfirst_m_b32(m, vl);

        if (first < 0) {
            vfloat32m1_t vlast = __riscv_vslidedown_vx_f32m1(vps, vl - 1, vl);
            tempP = __riscv_vfmv_f_s_f32m1_f32(vlast);
            i += (int)vl;
        } else {
            vfloat32m1_t vcross = __riscv_vslidedown_vx_f32m1(vps, (size_t)first, vl);
            float seg = __riscv_vfmv_f_s_f32m1_f32(vcross);
            if (seg > p) p = seg;
            tempP = 0.0f;
            i += (int)first + 1;
        }
    }

    return (p > tempP) ? p : tempP;
}

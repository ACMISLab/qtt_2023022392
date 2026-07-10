/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4368
 * Dataset record id: teacher::codenet_a833fed4d6ae5f46_simple_seed::grounded_direct_v1
 * sample_id: codenet_a833fed4d6ae5f46_simple_seed
 * split: train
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
void codenet_simple_seed_fp_v1_simple_seed(float *dst, const float *src, int n, float scale, float bias) {
    int i = 0;
    while (i < n) {
        float v = src[i];
        float r = v * scale + bias;
        r = (r < -1000.0f) ? -1000.0f : r;
        r = (r > 1000.0f) ? 1000.0f : r;
        dst[i] = r;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(float *dst, const float *src, int n, float scale, float bias)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(src + i, vl);
        vfloat32m1_t r = __riscv_vfmul_vf_f32m1(v, scale, vl);
        r = __riscv_vfadd_vf_f32m1(r, bias, vl);
        vbool32_t m_lo = __riscv_vmflt_vf_f32m1_b32(r, -1000.0f, vl);
        r = __riscv_vfmerge_vfm_f32m1(r, -1000.0f, m_lo, vl);
        vbool32_t m_hi = __riscv_vmfgt_vf_f32m1_b32(r, 1000.0f, vl);
        r = __riscv_vfmerge_vfm_f32m1(r, 1000.0f, m_hi, vl);
        __riscv_vse32_v_f32m1(dst + i, r, vl);
        i += (int)vl;
    }
}

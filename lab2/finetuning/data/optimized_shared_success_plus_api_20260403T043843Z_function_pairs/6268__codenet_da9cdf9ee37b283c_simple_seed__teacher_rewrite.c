/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6268
 * Dataset record id: teacher::codenet_da9cdf9ee37b283c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_da9cdf9ee37b283c_simple_seed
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
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n, int m, float sum) {
    if (n <= 0 || m <= 0 || m > n) return 0;
    float k = sum / (4.0f * (float)m);
    int ge_count = 0;
    for (int i = 0; i < n; ++i) {
        ge_count += (a[i] >= k) ? 1 : 0;
    }
    return (ge_count >= m) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n, int m, float sum)
{
    if (n <= 0 || m <= 0 || m > n) return 0;

    float k = sum / (4.0f * (float)m);

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t vacc = vzero;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vbool32_t m_ge = __riscv_vmfge_vf_f32m1_b32(va, k, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ge, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
        i += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl0);
    int ge_count = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return (ge_count >= m) ? 1 : 0;
}

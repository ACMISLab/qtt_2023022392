/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5294
 * Dataset record id: teacher::codenet_d25fd81c16f19d7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_d25fd81c16f19d7d_simple_seed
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
double snuke(int n, float *restrict out, int len) {
    int m = n;
    int k = 0;
    while (m > 0) {
        k += m % 10;
        m /= 10;
    }
    double r = n / (double)k;
    for (int i = 0; i < len; ++i) {
        out[i] = (float)r;
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double snuke(int n, float *restrict out, int len)
{
    int m = n;
    int k = 0;
    while (m > 0) {
        k += m % 10;
        m /= 10;
    }
    double r = n / (double)k;
    float rf = (float)r;

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vfloat32m1_t v = __riscv_vfmv_v_f_f32m1(rf, vl);
        __riscv_vse32_v_f32m1(out + i, v, vl);
        i += (int)vl;
    }

    return r;
}

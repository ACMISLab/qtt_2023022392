/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2809
 * Dataset record id: teacher::codenet_6744e0710e01b1a3_simple_seed::grounded_direct_v1
 * sample_id: codenet_6744e0710e01b1a3_simple_seed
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
double codenet_simple_seed_fp_v1(double n, float *restrict out, int len)
{
    double x = n;
    double y = 1.0;
    double e = 0.000001;

    while (x - y > e)
    {
        x = (x + y) / 2.0;
        y = n / x;
    }

    int i = 0;
    while (i < len)
    {
        out[i] = (float)x;
        i++;
    }

    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(double n, float *restrict out, int len)
{
    double x = n;
    double y = 1.0;
    double e = 0.000001;

    while (x - y > e) {
        x = (x + y) / 2.0;
        y = n / x;
    }

    int i = 0;
    float xf = (float)x;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - i));
        vfloat32m8_t vout = __riscv_vfmv_v_f_f32m8(xf, vl);
        __riscv_vse32_v_f32m8(out + i, vout, vl);
        i += (int)vl;
    }

    return x;
}

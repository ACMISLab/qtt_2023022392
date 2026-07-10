/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4459
 * Dataset record id: teacher::codenet_ac0242ac200c02fc_simple_seed::grounded_direct_v1
 * sample_id: codenet_ac0242ac200c02fc_simple_seed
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
long long f(long long x, float *restrict a, int n) {
    int k = 0, res = 0;
    long long t = x;
    while (t) {
        res++;
        t /= 10;
    }
    t = (long long)res;

    double Max = 0.0;
    long long u = x;
    while (u) {
        int d = (int)(u % 10);
        double dd = (double)d;
        Max = (dd > Max) ? dd : Max;
        u /= 10;
    }

    int i = 0;
    while (i < n) {
        float v = a[i];
        double y = (double)v + Max + (double)t;
        a[i] = (float)(y + (double)k);
        i++;
    }

    return (long long)(Max + (double)t);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long f(long long x, float *restrict a, int n)
{
    int k = 0, res = 0;
    long long t = x;
    while (t) {
        res++;
        t /= 10;
    }
    t = (long long)res;

    double Max = 0.0;
    long long u = x;
    while (u) {
        int d = (int)(u % 10);
        double dd = (double)d;
        Max = (dd > Max) ? dd : Max;
        u /= 10;
    }

    float addc = (float)(Max + (double)t + (double)k);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(a + i, vl);
        vfloat32m8_t vout = __riscv_vfadd_vf_f32m8(vx, addc, vl);
        __riscv_vse32_v_f32m8(a + i, vout, vl);
        i += (int)vl;
    }

    return (long long)(Max + (double)t);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4934
 * Dataset record id: teacher::codenet_c1135494d354725d_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1135494d354725d_simple_seed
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
double codenet_simple_seed_fp_v1(long long n, double *restrict out, int len) {
    double res;
    int sum = 0;
    long long nn = n;
    while (nn) {
        sum += (int)(nn % 10);
        nn /= 10;
    }
    res = (double)(n / (double)sum);

    int i = 0;
    while (i < len) {
        out[i] = res;
        ++i;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(long long n, double *restrict out, int len)
{
    double res;
    int sum = 0;
    long long nn = n;
    while (nn) {
        sum += (int)(nn % 10);
        nn /= 10;
    }
    res = (double)(n / (double)sum);

    if (len > 0) {
        double *p = out;
        int remaining = len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
            vfloat64m1_t vres = __riscv_vfmv_v_f_f64m1(res, vl);
            __riscv_vse64_v_f64m1(p, vres, vl);
            p += vl;
            remaining -= (int)vl;
        }
    }
    return res;
}

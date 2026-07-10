/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7283
 * Dataset record id: teacher::codenet_7a35518616eac175_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a35518616eac175_simple_seed
 * split: test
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
double codenet_simple_seed_fp_v1_simple_seed(char *restrict T, int k_idx,
                                             const float *restrict in,
                                             float *restrict out, int n,
                                             double *restrict mini_inout)
{
    long long strtoll(const char *nptr, char **endptr, int base);

    T[k_idx] = '9';
    long long M = strtoll(T, (char **)0, 10);

    if (M < 0) M = -M;

    long long ds = 0;
    long long t = M;
    for (int k = 0; k < 20; ++k) {
        ds += (t % 10);
        t /= 10;
    }
    if (ds == 0) ds = 1;

    double temp = (double)M / (double)ds;

    if (mini_inout) {
        double mini = *mini_inout;
        if (mini > temp) *mini_inout = temp;
    }

    float scale = (float)temp;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * scale;
    }

    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(char *restrict T, int k_idx, const float *restrict in, float *restrict out, int n, double *restrict mini_inout)
{
    long long strtoll(const char *nptr, char **endptr, int base);

    T[k_idx] = '9';
    long long M = strtoll(T, (char **)0, 10);

    if (M < 0) M = -M;

    long long ds = 0;
    long long t = M;
    for (int k = 0; k < 20; ++k) {
        ds += (t % 10);
        t /= 10;
    }
    if (ds == 0) ds = 1;

    double temp = (double)M / (double)ds;

    if (mini_inout) {
        double mini = *mini_inout;
        if (mini > temp) *mini_inout = temp;
    }

    float scale = (float)temp;

    const float *pin = in;
    float *pout = out;
    size_t remaining = (size_t)n;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vfloat32m8_t vin = __riscv_vle32_v_f32m8(pin, vl);
        vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vin, scale, vl);
        __riscv_vse32_v_f32m8(pout, vout, vl);
        pin += vl;
        pout += vl;
        remaining -= vl;
    }

    return temp;
}

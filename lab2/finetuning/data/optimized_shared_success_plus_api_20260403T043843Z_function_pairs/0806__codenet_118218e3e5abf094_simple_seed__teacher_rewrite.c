/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0806
 * Dataset record id: teacher::codenet_118218e3e5abf094_simple_seed::grounded_direct_v1
 * sample_id: codenet_118218e3e5abf094_simple_seed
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
double simple_seed_fp(double *out, const double *in, int len, int n, int k){
    double p;
    if(n > k && n > 0) p = (double)(n - k + 1) / (double)n;
    else p = 1.0;
    for(int i = 0; i < len; ++i) out[i] = in[i] * p;
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp(double *out, const double *in, int len, int n, int k)
{
    double p;
    if (n > k && n > 0)
        p = (double)(n - k + 1) / (double)n;
    else
        p = 1.0;

    if (len > 0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)len);
        int vlmax_i = (int)vlmax;

        int i = 0;
        while (i + vlmax_i <= len) {
            size_t vl = vlmax;
            vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vin, p, vl);
            __riscv_vse64_v_f64m1(out + i, vout, vl);
            i += vlmax_i;
        }

        if (i < len) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
            vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vin, p, vl);
            __riscv_vse64_v_f64m1(out + i, vout, vl);
        }
    }

    return p;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3216
 * Dataset record id: teacher::codenet_79f62e7aef1558a3_simple_seed::grounded_direct_v1
 * sample_id: codenet_79f62e7aef1558a3_simple_seed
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
void pow_scale_apply(double a, unsigned long long b, const double *restrict in, double *restrict out, int n){
    double res = 1.0;
    double sum = a;
    while(b){
        if(b & 1ULL) res = res * sum;
        sum = sum * sum;
        b >>= 1;
    }
    int i = 0;
    while(i < n){
        out[i] = in[i] * res;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pow_scale_apply(double a, unsigned long long b, const double *restrict in, double *restrict out, int n)
{
    double res = 1.0;
    double sum = a;
    while (b) {
        if (b & 1ULL) res = res * sum;
        sum = sum * sum;
        b >>= 1;
    }

    size_t i = 0;
    size_t n_left = (n <= 0) ? 0u : (size_t)n;
    while (i < n_left) {
        size_t vl = __riscv_vsetvl_e64m8(n_left - i);
        vfloat64m8_t vin = __riscv_vle64_v_f64m8(in + i, vl);
        vfloat64m8_t vout = __riscv_vfmul_vf_f64m8(vin, res, vl);
        __riscv_vse64_v_f64m8(out + i, vout, vl);
        i += vl;
    }
}

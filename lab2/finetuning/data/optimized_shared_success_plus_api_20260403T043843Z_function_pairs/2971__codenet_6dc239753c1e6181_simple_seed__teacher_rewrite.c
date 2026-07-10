/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2971
 * Dataset record id: teacher::codenet_6dc239753c1e6181_simple_seed::grounded_direct_v1
 * sample_id: codenet_6dc239753c1e6181_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(long long v, const float *restrict in, float *restrict out, int n) {
    int ret = 0;
    for (long long p = 1; v / p; p *= 10) {
        ret += (int)((v / p) % 10);
    }
    float add = (float)ret;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] + add;
    }
    return (double)ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(long long v, const float *restrict in, float *restrict out, int n)
{
    int ret = 0;
    for (long long p = 1; v / p; ) {
        ret += (int)((v / p) % 10);
        if (p > (9223372036854775807LL / 10LL)) {
            break;
        }
        p *= 10;
    }

    float add = (float)ret;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t vin = __riscv_vle32_v_f32m8(in + i, vl);
        vfloat32m8_t vout = __riscv_vfadd_vf_f32m8(vin, add, vl);
        __riscv_vse32_v_f32m8(out + i, vout, vl);
        i += (int)vl;
    }

    return (double)ret;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0899
 * Dataset record id: teacher::codenet_1966b623f488a4a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_1966b623f488a4a8_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict x, float *restrict y, int n, int k) {
    double res = 1.0;
    for (int i = 0; i < n; i++) {
        res *= 0.5;
        y[i] = x[i] * 0.5f;
    }
    for (int i = 0; i < k; i++) {
        res *= (double)(n - i);
        res /= (double)(k - i);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict x, float *restrict y, int n, int k)
{
    double res = 1.0;

    if (n > 0) {
        const float half = 0.5f;

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
            vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
            vfloat32m4_t vy = __riscv_vfmul_vf_f32m4(vx, half, vl);
            __riscv_vse32_v_f32m4(y + i, vy, vl);
            i += (int)vl;
        }

        unsigned int t = (unsigned int)n;
        double pow_half = 1.0;
        double cur = 0.5;
        while (t) {
            if (t & 1u) pow_half *= cur;
            cur *= cur;
            t >>= 1;
        }
        res *= pow_half;
    }

    for (int i = 0; i < k; i++) {
        res *= (double)(n - i);
        res /= (double)(k - i);
    }

    return res;
}

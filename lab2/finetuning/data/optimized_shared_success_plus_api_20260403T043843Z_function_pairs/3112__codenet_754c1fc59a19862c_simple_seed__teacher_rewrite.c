/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3112
 * Dataset record id: teacher::codenet_754c1fc59a19862c_simple_seed::grounded_direct_v1
 * sample_id: codenet_754c1fc59a19862c_simple_seed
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
int codenet_simple_seed_fp_v1(int a, int b, const float *restrict in, float *restrict out, int n) {
    int x;
    if (a == b) {
        x = 2 * a - 2;
    } else {
        x = (int)(2.0L * __builtin_sqrtl((long double)a * (long double)b - 0.5L) - 2.0L);

        long long ab = (long long)a * (long long)b;
        int st = 1, ed = 2000000000, mid;
        while (ed - st >= 2) {
            mid = (st + ed) / 2;
            if ((ab - 1) / (long long)mid >= (long long)b) st = mid;
            else ed = mid;
        }
        if ((ab - 1) / (long long)st == (long long)b) x--;
    }

    for (int i = 0; i < n; ++i) {
        out[i] = in[i] + (float)x;
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(int a, int b, const float *restrict in, float *restrict out, int n)
{
    int x;
    if (a == b) {
        x = 2 * a - 2;
    } else {
        x = (int)(2.0L * __builtin_sqrtl((long double)a * (long double)b - 0.5L) - 2.0L);

        long long ab = (long long)a * (long long)b;
        int st = 1, ed = 2000000000, mid;
        while (ed - st >= 2) {
            mid = (st + ed) / 2;
            if ((ab - 1) / (long long)mid >= (long long)b)
                st = mid;
            else
                ed = mid;
        }
        if ((ab - 1) / (long long)st == (long long)b)
            x--;
    }

    const float xf = (float)x;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vout = __riscv_vfadd_vf_f32m1(vin, xf, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
    return x;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6092
 * Dataset record id: teacher::codenet_627bd4fdccc8cfbe_simple_seed::whitelist_strict_v1
 * sample_id: codenet_627bd4fdccc8cfbe_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
long long ppow(const long long *x_in, const long long *n_in, long long mod) {
    long long x = x_in[0];
    long long n = n_in[0];
    long long ans = 1;
    while (n > 0) {
        if ((n & 1LL) == 1LL) {
            ans = ans * x;
        }
        x = x * x;
        n >>= 1;
        x %= mod;
        ans %= mod;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long ppow(const long long *x_in, const long long *n_in, long long mod)
{
    long long x = x_in[0];
    long long n = n_in[0];
    long long ans = 1;

    const size_t vl2 = __riscv_vsetvl_e64m1(2);
    int64_t in0[2];
    int64_t in1[2];
    int64_t out[2];

    while (n > 0) {
        in0[0] = (int64_t)ans;
        in0[1] = (int64_t)x;
        in1[0] = (int64_t)x;
        in1[1] = (int64_t)x;

        vint64m1_t v0 = __riscv_vle64_v_i64m1(in0, vl2);
        vint64m1_t v1 = __riscv_vle64_v_i64m1(in1, vl2);
        vint64m1_t vprod = __riscv_vmul_vv_i64m1(v0, v1, vl2);
        __riscv_vse64_v_i64m1(out, vprod, vl2);

        if ((n & 1LL) != 0) ans = (long long)out[0];
        x = (long long)out[1];

        n >>= 1;
        x %= mod;
        ans %= mod;
    }

    return ans;
}

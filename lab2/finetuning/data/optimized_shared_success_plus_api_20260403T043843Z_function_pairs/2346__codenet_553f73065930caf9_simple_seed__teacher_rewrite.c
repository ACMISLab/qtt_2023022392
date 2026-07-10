/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2346
 * Dataset record id: teacher::codenet_553f73065930caf9_simple_seed::grounded_direct_v1
 * sample_id: codenet_553f73065930caf9_simple_seed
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
long long build_ret_from_digits_max(int *restrict v, int n, int t) {
    const int MAX = 1;
    long long ret = 0;
    if (t == MAX) {
        for (int i = 0; i < n - 1; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (v[i] > v[j]) {
                    int tmp = v[i];
                    v[i] = v[j];
                    v[j] = tmp;
                }
            }
        }
        for (int i = n - 1; i >= 0; --i) {
            ret = ret * 10 + v[i];
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_ret_from_digits_max(int *restrict v, int n, int t)
{
    const int MAX = 1;
    if (t != MAX || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            int a = v[i];
            int b = v[j];
            if (a > b) {
                v[i] = b;
                v[j] = a;
            }
        }
    }

    size_t len = (size_t)n;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int64_t pow10[vlmax + 1];
    pow10[0] = 1;
    for (size_t j = 1; j <= vlmax; ++j) {
        pow10[j] = pow10[j - 1] * 10;
    }

    int64_t pow_base = 1;
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1(len - i);

        vint32m1_t vv32 = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
        vint64m2_t vv64 = __riscv_vsext_vf2_i64m2(vv32, vl);

        vint64m2_t vpow = __riscv_vle64_v_i64m2(pow10, vl);
        vpow = __riscv_vmul_vx_i64m2(vpow, pow_base, vl);

        vint64m2_t vprod = __riscv_vmul_vv_i64m2(vv64, vpow, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vprod, vl);

        pow_base *= pow10[vl];
        i += vl;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vinit, vlmax);
    int64_t ret64 = 0;
    __riscv_vse64_v_i64m1(&ret64, red, 1);
    return (long long)ret64;
}

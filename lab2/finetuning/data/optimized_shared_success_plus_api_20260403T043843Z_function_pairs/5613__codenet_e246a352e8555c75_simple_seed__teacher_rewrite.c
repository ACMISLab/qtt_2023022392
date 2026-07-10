/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5613
 * Dataset record id: teacher::codenet_e246a352e8555c75_simple_seed::grounded_direct_v1
 * sample_id: codenet_e246a352e8555c75_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
long mypow(long *arr, int n, long b) {
    long ans = 1;
    while (b > 0) {
        ans *= 10;
        --b;
    }
    int i = 0;
    while (i < n) {
        arr[i] = arr[i] * ans;
        ++i;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long mypow(long *arr, int n, long b)
{
    long ans = 1;
    while (b > 0) {
        ans *= 10;
        --b;
    }

    if (n <= 0) {
        return ans;
    }

    const int64_t scale = (int64_t)ans;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(arr + i), vl);
        v = __riscv_vmul_vx_i64m1(v, scale, vl);
        __riscv_vse64_v_i64m1((int64_t *)(arr + i), v, vl);
        i += (int)vl;
    }

    return ans;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3674
 * Dataset record id: teacher::codenet_8cbb58cfff1026c3_simple_seed::grounded_direct_v1
 * sample_id: codenet_8cbb58cfff1026c3_simple_seed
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
int prime(int n, int *is_prime) {
    int sum = 0;
    int limit = 2 * n;
    for (int i = 0; i <= limit; ++i) {
        int v = (i >= 2);
        is_prime[i] = v;
        sum += v;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime(int n, int *is_prime) {
    int limit = 2 * n;
    if (limit < 0) {
        return 0;
    }

    if (limit >= 0) {
        is_prime[0] = 0;
    }
    if (limit >= 1) {
        is_prime[1] = 0;
    }

    int32_t *p = (int32_t *)is_prime;
    int i = 2;
    while (i <= limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i + 1));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);
        i += (int)vl;
    }

    return (limit >= 2) ? (limit - 1) : 0;
}

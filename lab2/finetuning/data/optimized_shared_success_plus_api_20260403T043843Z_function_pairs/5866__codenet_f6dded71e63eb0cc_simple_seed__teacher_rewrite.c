/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5866
 * Dataset record id: teacher::codenet_f6dded71e63eb0cc_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6dded71e63eb0cc_simple_seed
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
int dig(const int *arr, int n) {
    int sum = 0;
    int i = 0;
    while (i < n) {
        sum += arr[i] % 10;
        i++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dig(const int *arr, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    const size_t vec_end = (size_t)n - ((size_t)n % vl);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    for (size_t i = 0; i < vec_end; i += vl) {
        const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        const vint32m1_t r = __riscv_vrem_vx_i32m1(v, 10, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, r, vl);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (int i = (int)vec_end; i < n; ++i) {
        sum += arr[i] % 10;
    }
    return sum;
}

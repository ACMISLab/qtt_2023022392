/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5798
 * Dataset record id: teacher::codenet_f1892e9f4deeea25_simple_seed::grounded_direct_v1
 * sample_id: codenet_f1892e9f4deeea25_simple_seed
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
int simple_seed_fn(const int *arr, int m, int y, int d) {
    int ret = (y - 1) * 39 * 5 + ((y - 1) / 3) * 5;
    int y3 = (y % 3 == 0);
    for (int i = 1; i < m; ++i) {
        ret += arr[i] + 19 + ((i % 2) || y3);
    }
    return ret + d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_fn(const int *arr, int m, int y, int d)
{
    int ret = (y - 1) * 39 * 5 + ((y - 1) / 3) * 5;
    int y3 = (y % 3 == 0);

    if (m <= 1) {
        return ret + d;
    }

    int n = m - 1;
    const int32_t *base = (const int32_t *)(arr + 1);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1(base + idx, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += (int)vl;
    }

    int32_t sum;
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    __riscv_vse32_v_i32m1(&sum, vred, 1);

    ret += (int)sum;
    ret += n * 19;
    ret += y3 ? n : (m / 2);
    return ret + d;
}

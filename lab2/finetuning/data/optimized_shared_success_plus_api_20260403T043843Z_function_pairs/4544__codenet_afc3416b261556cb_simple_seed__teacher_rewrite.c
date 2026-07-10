/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4544
 * Dataset record id: teacher::codenet_afc3416b261556cb_simple_seed::grounded_direct_v1
 * sample_id: codenet_afc3416b261556cb_simple_seed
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
int simple_seed_sum(const int *arr, int m) {
    int sum = 0;
    for (int i = 1; i < m; ++i) {
        sum += arr[i] + 19 + (i & 1);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_sum(const int *arr, int m)
{
    if (m <= 1) return 0;

    int n = m - 1;
    const int *base = arr + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);
    sum += 19 * n;
    sum += m / 2;
    return sum;
}

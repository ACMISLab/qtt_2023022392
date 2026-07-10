/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0785
 * Dataset record id: teacher::codenet_101ab528490c72be_simple_seed::grounded_direct_v1
 * sample_id: codenet_101ab528490c72be_simple_seed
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
int simple_seed_sum(const int *arr, int m, int y) {
    int sum = 0;
    for (int i = 1; i < m; ++i) {
        sum += arr[i] + 195;
        sum += ((y % 3) == 0 || (i % 2) == 1) ? 20 : 19;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_sum(const int *arr, int m, int y)
{
    if (m <= 1) return 0;

    int n = m - 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)arr + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum_arr = 0;
    __riscv_vse32_v_i32m1(&sum_arr, vred, 1);

    int cond_sum;
    if ((y % 3) == 0) {
        cond_sum = n * 20;
    } else {
        int odd_cnt = (n + 1) / 2;
        int even_cnt = n / 2;
        cond_sum = odd_cnt * 20 + even_cnt * 19;
    }

    return (int)sum_arr + n * 195 + cond_sum;
}

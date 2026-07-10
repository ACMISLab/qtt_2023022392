/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4452
 * Dataset record id: teacher::codenet_abf0b75ee5dd0574_simple_seed::grounded_direct_v1
 * sample_id: codenet_abf0b75ee5dd0574_simple_seed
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
int compute_score_simple(const int *a, int m, int y, int d) {
    int ans = 0;
    int dai = (y % 3 == 0);
    for (int i = 1; i < m; ++i) {
        ans += a[i] + ((dai || (i % 2 != 0)) ? 20 : 19);
    }
    ans += d;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_score_simple(const int *a, int m, int y, int d)
{
    int dai = (y % 3 == 0);
    if (m <= 1) return d;

    int n = m - 1;

    size_t count = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    const int32_t *p = (const int32_t *)(a + 1);
    size_t vec_count = count - (count % vl);

    for (size_t idx = 0; idx < vec_count; idx += vl) {
        vint32m1_t va = __riscv_vle32_v_i32m1(p + idx, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, va, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t sum_a32 = 0;
    __riscv_vse32_v_i32m1(&sum_a32, vres, (size_t)1);
    int sum_a = (int)sum_a32;
    for (size_t idx = vec_count; idx < count; ++idx) {
        sum_a += (int)p[idx];
    }

    int add_sum;
    if (dai) {
        add_sum = 20 * n;
    } else {
        int odd_count = m / 2;
        add_sum = 19 * n + odd_count;
    }

    return sum_a + add_sum + d;
}

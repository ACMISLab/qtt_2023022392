/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1577
 * Dataset record id: teacher::codenet_38359ddc6bcdf0f6_simple_seed::grounded_direct_v1
 * sample_id: codenet_38359ddc6bcdf0f6_simple_seed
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
int reduce_tail_sum(const int *data, int k) {
    int i;
    int sum = 0;
    int sum_max;
    for (i = k; i > 0; --i) {
        sum += data[i - 1];
    }
    sum_max = sum;
    return sum_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_tail_sum(const int *data, int k)
{
    if (k <= 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)data;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < k) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum32 = 0;
    __riscv_vse32_v_i32m1(&sum32, red, (size_t)1);
    return (int)sum32;
}

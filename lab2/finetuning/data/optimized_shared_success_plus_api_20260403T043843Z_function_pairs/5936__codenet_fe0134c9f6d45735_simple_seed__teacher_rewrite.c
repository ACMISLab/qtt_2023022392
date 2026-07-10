/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5936
 * Dataset record id: teacher::codenet_fe0134c9f6d45735_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe0134c9f6d45735_simple_seed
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
int reverse_sum_prefix(const int *v, int max_index)
{
    int total = 0;
    for (int i = max_index; i >= 0; --i) {
        total += v[i];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_sum_prefix(const int *v, int max_index)
{
    if (max_index < 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)v;
    const size_t n = (size_t)max_index + 1;

    const size_t vl_acc = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    size_t i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1(n - i);
        const vint32m1_t vec = __riscv_vle32_v_i32m1(base + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vec, vl);
        i += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_acc);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, red, 1);
    return (int)total;
}

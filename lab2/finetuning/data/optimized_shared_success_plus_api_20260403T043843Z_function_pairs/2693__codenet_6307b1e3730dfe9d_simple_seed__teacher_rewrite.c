/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2693
 * Dataset record id: teacher::codenet_6307b1e3730dfe9d_simple_seed::grounded_direct_v1
 * sample_id: codenet_6307b1e3730dfe9d_simple_seed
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
unsigned long long update_min_sum_after_bellman_ford(int i, int V, unsigned long long *d, unsigned long long min_sum, void (*Bellman_Ford)(int))
{
    Bellman_Ford(i);
    unsigned long long sum = 0;
    for (int j = 0; j < V; ++j) {
        sum += d[j];
    }
    if (min_sum > sum) {
        min_sum = sum;
    }
    return min_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long update_min_sum_after_bellman_ford(int i, int V, unsigned long long *d, unsigned long long min_sum, void (*Bellman_Ford)(int))
{
    Bellman_Ford(i);

    unsigned long long sum = 0;
    const unsigned long *dp = (const unsigned long *)(const void *)d;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int j = 0; j < V; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(V - j));
        vuint64m1_t v = __riscv_vle64_v_u64m1(dp + j, vl);
        vacc = __riscv_vadd_vv_u64m1(vacc, v, vl);
        j += (int)vl;
    }

    vuint64m1_t acc0 = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t red = __riscv_vredsum_vs_u64m1_u64m1(vacc, acc0, vlmax);
    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    unsigned long sum_ul = 0;
    __riscv_vse64_v_u64m1(&sum_ul, red, vl1);
    sum = (unsigned long long)sum_ul;

    if (min_sum > sum) {
        min_sum = sum;
    }
    return min_sum;
}

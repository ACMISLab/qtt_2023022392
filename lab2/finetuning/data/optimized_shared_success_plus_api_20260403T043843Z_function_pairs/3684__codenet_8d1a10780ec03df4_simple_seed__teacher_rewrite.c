/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3684
 * Dataset record id: teacher::codenet_8d1a10780ec03df4_simple_seed::grounded_direct_v1
 * sample_id: codenet_8d1a10780ec03df4_simple_seed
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
long long sum_node_min(int m, const long long *node_min) {
    long long cnt = 0;
    for (int i = 0; i < m; i++) {
        cnt += node_min[i];
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sum_node_min(int m, const long long *node_min)
{
    if (m <= 0) {
        return 0;
    }

    const int64_t *base = (const int64_t *)(const void *)node_min;
    size_t n = (size_t)m;

    size_t vlmax = __riscv_vsetvl_e64m1(n);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vint64m1_t v = __riscv_vle64_v_i64m1(base + i, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);
    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}

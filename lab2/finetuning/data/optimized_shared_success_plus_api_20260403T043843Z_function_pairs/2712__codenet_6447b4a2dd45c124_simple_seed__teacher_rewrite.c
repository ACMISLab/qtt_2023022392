/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2712
 * Dataset record id: teacher::codenet_6447b4a2dd45c124_simple_seed::grounded_direct_v1
 * sample_id: codenet_6447b4a2dd45c124_simple_seed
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
long long fenwick_sum_until(const long long *tree, int pos) {
    long long acc = 0;
    while (pos > 0) {
        acc += *(tree + pos);
        pos -= pos & -pos;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fenwick_sum_until(const long long *tree, int pos)
{
    int64_t vals[64];
    int n = 0;

    while (pos > 0) {
        vals[n++] = (int64_t)tree[pos];
        pos -= pos & -pos;
    }

    if (n <= 0) {
        return 0;
    }

    int64_t acc = 0;
    int i = 0;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    if (vlmax > 0) {
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            vint64m1_t v = __riscv_vle64_v_i64m1(vals + i, vlmax);
            vacc = __riscv_vadd_vv_i64m1(vacc, v, vlmax);
        }
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        acc = __riscv_vmv_x_s_i64m1_i64(vsum);
    }

    for (; i < n; ++i) {
        acc += vals[i];
    }

    return (long long)acc;
}

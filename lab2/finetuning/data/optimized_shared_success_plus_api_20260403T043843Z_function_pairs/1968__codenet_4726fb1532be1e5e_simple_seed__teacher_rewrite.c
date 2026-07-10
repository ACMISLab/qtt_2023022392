/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1968
 * Dataset record id: teacher::codenet_4726fb1532be1e5e_simple_seed::grounded_direct_v1
 * sample_id: codenet_4726fb1532be1e5e_simple_seed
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
long long max_window_sum(const long long *as, int n, int k) {
    if (k <= 0 || k > n) return 0;
    long long acc = 0;
    for (int i = 0; i < k; i++) {
        acc += as[i];
    }
    long long cand = acc;
    for (int i = k; i < n; i++) {
        acc -= as[i - k];
        acc += as[i];
        if (acc > cand) cand = acc;
    }
    return cand;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_window_sum(const long long *as, int n, int k)
{
    if (k <= 0 || k > n) return 0;

    const int64_t *p = (const int64_t *)as;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)k);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    while (i < k) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(k - i));
        vint64m1_t v = __riscv_vle64_v_i64m1(p + i, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
        i += (int)vl;
    }

    const size_t vl1 = __riscv_vsetvl_e64m1(1);
    int64_t reduce_buf[1];
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    __riscv_vse64_v_i64m1(reduce_buf, vred, vl1);
    long long acc = (long long)reduce_buf[0];

    long long cand = acc;
    for (i = k; i < n; ++i) {
        acc -= as[i - k];
        acc += as[i];
        if (acc > cand) cand = acc;
    }

    return cand;
}

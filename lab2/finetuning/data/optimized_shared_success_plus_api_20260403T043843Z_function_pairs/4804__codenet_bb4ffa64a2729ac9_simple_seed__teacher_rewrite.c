/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4804
 * Dataset record id: teacher::codenet_bb4ffa64a2729ac9_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb4ffa64a2729ac9_simple_seed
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
long long getSum(const long long *S, int i) {
    long long s = 0;
    while (i > 0) {
        s += S[i];
        i -= i & -i;
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long getSum(const long long *S, int i)
{
    if (i <= 0) return 0;

    long long vals[32];
    int cnt = 0;
    while (i > 0) {
        vals[cnt++] = S[i];
        i -= (i & -i);
    }

    const int64_t *ptr = (const int64_t *)vals;
    int remaining = cnt;

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
        vint64m1_t v = __riscv_vle64_v_i64m1(ptr, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
        ptr += (int)vl;
        remaining -= (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);
    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}

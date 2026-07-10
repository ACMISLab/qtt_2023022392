/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4467
 * Dataset record id: teacher::codenet_ac4cc65166fdaa35_simple_seed::grounded_direct_v1
 * sample_id: codenet_ac4cc65166fdaa35_simple_seed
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
long simple_seed(const long *restrict b, long L) {
    long ans = 0;
    long p10 = 1;
    for (long i = 0; i < L; ++i) {
        ans += b[i] * p10;
        p10 *= 10;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long simple_seed(const long *restrict b, long L)
{
    if (L <= 0) return 0;

    const int64_t *bp = (const int64_t *)b;

    long p10 = 1;

    const int64_t pow10[17] = {
        1LL,
        10LL,
        100LL,
        1000LL,
        10000LL,
        100000LL,
        1000000LL,
        10000000LL,
        100000000LL,
        1000000000LL,
        10000000000LL,
        100000000000LL,
        1000000000000LL,
        10000000000000LL,
        100000000000000LL,
        1000000000000000LL,
        10000000000000000LL
    };

    size_t vl_init = __riscv_vsetvl_e64m1((size_t)((L < 16) ? L : 16));
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl_init);

    long i = 0;
    while (i < L) {
        long remaining = L - i;
        size_t avl = (remaining < 16) ? (size_t)remaining : (size_t)16;
        size_t vl = __riscv_vsetvl_e64m1(avl);

        vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)(bp + i), vl);
        vint64m1_t vpow = __riscv_vle64_v_i64m1(pow10, vl);
        vint64m1_t vscale = __riscv_vmul_vx_i64m1(vpow, (int64_t)p10, vl);
        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vb, vscale, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vprod, vl);
        p10 *= (long)pow10[vl];
        i += (long)vl;
    }

    size_t vl_red = __riscv_vsetvl_e64m1(vl_init);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl_red);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vl_red);
    int64_t ans = 0;
    __riscv_vse64_v_i64m1(&ans, vred, (size_t)1);
    return (long)ans;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5959
 * Dataset record id: teacher::codenet_ff5d499250a4ed60_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff5d499250a4ed60_simple_seed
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
unsigned long long v2ull(const int *restrict v, int n) {
    unsigned long long res = 0ULL;
    for (int i = 0; i < n; ++i) {
        res = res * 10ULL + (unsigned long long)v[i];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long v2ull(const int *restrict v, int n)
{
    if (n <= 0) return 0ULL;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    uint64_t pow10_step[vlmax + 1];
    pow10_step[0] = 1ULL;
    for (size_t k = 1; k <= vlmax; ++k) {
        pow10_step[k] = pow10_step[k - 1] * 10ULL;
    }

    size_t vl64max = __riscv_vsetvl_e64m2(vlmax);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vl64max);

    uint64_t pow10_pos = 1ULL;
    const int32_t *p = (const int32_t *)v + (n - 1);
    size_t remaining = (size_t)n;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vdig32 = __riscv_vlse32_v_i32m1(p, (ptrdiff_t)-4, vl);

        p -= (ptrdiff_t)vl;
        remaining -= vl;

        size_t vl64 = __riscv_vsetvl_e64m2(vl);
        vint64m2_t vdig64s = __riscv_vsext_vf2_i64m2(vdig32, vl64);
        vuint64m2_t vdig64 = __riscv_vreinterpret_v_i64m2_u64m2(vdig64s);

        vuint64m2_t vpow = __riscv_vle64_v_u64m2(pow10_step, vl64);
        vuint64m2_t vweights = __riscv_vmul_vx_u64m2(vpow, pow10_pos, vl64);
        vuint64m2_t vterm = __riscv_vmul_vv_u64m2(vdig64, vweights, vl64);
        vacc = __riscv_vadd_vv_u64m2(vacc, vterm, vl64);

        pow10_pos *= pow10_step[vl];
    }

    size_t vlred = __riscv_vsetvl_e64m2(vlmax);
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0ULL, vl1);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlred);

    uint64_t out;
    __riscv_vse64_v_u64m1(&out, vred, vl1);
    return (unsigned long long)out;
}

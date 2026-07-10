/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4958
 * Dataset record id: teacher::codenet_c1fcff7071ea33c9_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1fcff7071ea33c9_simple_seed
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
int make(const char *restrict s, int n) {
    int a = 0;
    int p10 = 1;
    for (int i = 0; i < n; ++i) {
        a += ((int)(s[n - 1 - i] - '0')) * p10;
        p10 *= 10;
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int make(const char *restrict s, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t N = (size_t)n;
    uint32_t pow10[N];
    pow10[0] = 1u;
    for (size_t i = 1; i < N; ++i) {
        pow10[i] = pow10[i - 1] * 10u;
    }

    const uint8_t *p = (const uint8_t *)s + (N - 1u);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (size_t i = 0; i < N;) {
        size_t vl = __riscv_vsetvl_e32m1(N - i);

        __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vch = __riscv_vlse8_v_u8mf4(p - i, -(ptrdiff_t)1, vl);
        vuint8mf4_t vdig8 = __riscv_vsub_vx_u8mf4(vch, (uint8_t)'0', vl);

        vuint16mf2_t vdig16 = __riscv_vwaddu_vx_u16mf2(vdig8, 0, vl);
        vuint32m1_t vdig = __riscv_vwaddu_vx_u32m1(vdig16, 0, vl);

        __riscv_vsetvl_e32m1(vl);
        vuint32m1_t vpow = __riscv_vle32_v_u32m1(pow10 + i, vl);
        vuint32m1_t vprod = __riscv_vmul_vv_u32m1(vdig, vpow, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, vprod, vl);

        i += vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);

    uint32_t ans = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_u32m1(&ans, vred, vl1);
    return (int)ans;
}

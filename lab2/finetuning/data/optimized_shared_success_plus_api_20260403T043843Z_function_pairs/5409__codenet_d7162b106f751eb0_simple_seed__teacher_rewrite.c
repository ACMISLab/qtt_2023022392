/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5409
 * Dataset record id: teacher::codenet_d7162b106f751eb0_simple_seed::grounded_direct_v1
 * sample_id: codenet_d7162b106f751eb0_simple_seed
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
int getN(const char *restrict a, int l) {
    int ans = 0;
    for (int i = 0; i < l; ++i) {
        ans *= 10;
        ans += (int)a[i] - '0';
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getN(const char *restrict a, int l)
{
    if (l <= 0) {
        return 0;
    }

    int32_t weights[l];
    long long p = 1;
    for (int i = l - 1; i >= 0; --i) {
        weights[i] = (int32_t)p;
        p *= 10;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int idx = 0;
    while (idx < l) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - idx));
        size_t vl8 = __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vch = __riscv_vle8_v_u8mf4((const uint8_t *)(a + idx), vl8);
        vch = __riscv_vsub_vx_u8mf4(vch, (uint8_t)'0', vl8);

        vl = __riscv_vsetvl_e32m1(vl8);
        vuint32m1_t vdig_u32 = __riscv_vzext_vf4_u32m1(vch, vl);
        vint32m1_t vdig = __riscv_vreinterpret_v_u32m1_i32m1(vdig_u32);
        vint32m1_t vw = __riscv_vle32_v_i32m1(weights + idx, vl);

        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vdig, vw, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

        idx += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(vsum);
}

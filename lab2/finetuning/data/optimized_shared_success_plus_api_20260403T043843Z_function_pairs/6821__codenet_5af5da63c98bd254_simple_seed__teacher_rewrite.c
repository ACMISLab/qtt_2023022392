/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6821
 * Dataset record id: teacher::codenet_5af5da63c98bd254_simple_seed::grounded_direct_v1
 * sample_id: codenet_5af5da63c98bd254_simple_seed
 * split: val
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
int simple_seed_diff(const char *s, const int *pow0, int l) {
    int minNum = 0, maxNum = 0;
    for (int i = 0; i < l; ++i) {
        maxNum += (s[i] - '0') * pow0[i];
        minNum += (s[l - 1 - i] - '0') * pow0[i];
    }
    return maxNum - minNum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_diff(const char *s, const int *pow0, int l)
{
    if (l <= 0) {
        return 0;
    }

    const size_t vl32 = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl32);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl32);

    int i = 0;
    const int full = (vl32 == 0) ? 0 : (l - (l % (int)vl32));
    for (; i < full; i += (int)vl32) {
        const size_t vl8 = __riscv_vsetvl_e8mf4(vl32);

        const vint8mf4_t vfwdc = __riscv_vle8_v_i8mf4((const int8_t *)(s + i), vl8);
        const ptrdiff_t rev_stride = (ptrdiff_t)-1;
        const vint8mf4_t vrevc = __riscv_vlse8_v_i8mf4((const int8_t *)(s + (l - 1 - i)), rev_stride, vl8);

        vint8mf4_t vfwd = __riscv_vsub_vx_i8mf4(vfwdc, (int8_t)'0', vl8);
        vint8mf4_t vrev = __riscv_vsub_vx_i8mf4(vrevc, (int8_t)'0', vl8);
        vint8mf4_t vdiff8 = __riscv_vsub_vv_i8mf4(vfwd, vrev, vl8);

        vint32m1_t vdiff = __riscv_vsext_vf4_i32m1(vdiff8, vl8);
        vint32m1_t vpow = __riscv_vle32_v_i32m1((const int32_t *)(pow0 + i), vl32);

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdiff, vpow, vl32);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl32);
    }

    int32_t tail_sum = 0;
    for (; i < l; ++i) {
        const int d_fwd = (int)((unsigned char)s[i] - (unsigned char)'0');
        const int d_rev = (int)((unsigned char)s[l - 1 - i] - (unsigned char)'0');
        tail_sum += (int32_t)((d_fwd - d_rev) * pow0[i]);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero32, vl32);
    int32_t vec_sum = 0;
    __riscv_vse32_v_i32m1(&vec_sum, vsum, 1);

    return (int)(vec_sum + tail_sum);
}

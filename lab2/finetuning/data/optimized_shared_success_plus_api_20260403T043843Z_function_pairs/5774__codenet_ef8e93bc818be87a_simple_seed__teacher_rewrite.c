/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5774
 * Dataset record id: teacher::codenet_ef8e93bc818be87a_simple_seed::grounded_direct_v1
 * sample_id: codenet_ef8e93bc818be87a_simple_seed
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
int combine(const char *restrict val, int L) {
    int num = 0;
    int factor = 1;
    for (int i = L - 1; i >= 0; --i) {
        num += (int)val[i] * factor;
        factor *= 10;
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int combine(const char *restrict val, int L)
{
    if (L <= 0)
        return 0;

    size_t n = (size_t)L;
    size_t vl = __riscv_vsetvl_e8mf4(n);

    int32_t pow10[vl + 1];
    pow10[0] = 1;
    for (size_t i = 0; i < vl; ++i)
        pow10[i + 1] = pow10[i] * 10;

    (void)__riscv_vsetvl_e32m1(vl);
    vint32m1_t pow10_v = __riscv_vle32_v_i32m1(pow10, vl);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

    int factor_base = 1;
    size_t processed = 0;
    while (processed < n) {
        size_t remaining = n - processed;
        size_t m = (remaining < vl) ? remaining : vl;

        (void)__riscv_vsetvl_e32m1(vl);
        vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
        vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(idx, (uint32_t)m, vl);

        const int8_t *base = (const int8_t *)(val + (ptrdiff_t)(n - 1 - processed));
        ptrdiff_t byte_stride = -1;

        (void)__riscv_vsetvl_e8mf4(vl);
        vint8mf4_t bytes = __riscv_vlse8_v_i8mf4_m(mask, (const signed char *)base, byte_stride, vl);

        (void)__riscv_vsetvl_e32m1(vl);
        vint32m1_t digits = __riscv_vsext_vf4_i32m1(bytes, vl);
        digits = __riscv_vmerge_vvm_i32m1(vzero32, digits, mask, vl);

        vint32m1_t base_v = __riscv_vmv_v_x_i32m1(factor_base, vl);
        vint32m1_t factors = __riscv_vmul_vv_i32m1(base_v, pow10_v, vl);
        vint32m1_t contrib = __riscv_vmul_vv_i32m1(digits, factors, vl);
        acc = __riscv_vadd_vv_i32m1(acc, contrib, vl);

        factor_base *= pow10[m];
        processed += m;
    }

    (void)__riscv_vsetvl_e32m1(vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, vzero32, vl);

    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, red, 1);
    return (int)out;
}

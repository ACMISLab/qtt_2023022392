/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3757
 * Dataset record id: teacher::codenet_9072b0bcea3ea1bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_9072b0bcea3ea1bd_simple_seed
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
int digit_count_diff(int arys[restrict static 10], int aryl[restrict static 10]) {
    int sm = 0;
    int l = 0;
    for (int i = 0; i < 10; ++i) {
        while (arys[i]) {
            sm = sm * 10 + i;
            arys[i]--;
        }
        while (aryl[9 - i]) {
            l = l * 10 + (9 - i);
            aryl[9 - i]--;
        }
    }
    return l - sm;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_count_diff(int arys[restrict static 10], int aryl[restrict static 10])
{
    int32_t cnts_s[10];
    int32_t cnts_l[10];
    int32_t total = 0;

    for (int i = 0; i < 10;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - i));

        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(arys + i), vl);
        vint32m1_t vlv = __riscv_vle32_v_i32m1((const int32_t *)(aryl + i), vl);

        __riscv_vse32_v_i32m1((int32_t *)(cnts_s + i), vs, vl);
        __riscv_vse32_v_i32m1((int32_t *)(cnts_l + i), vlv, vl);

        vint32m1_t vtot = __riscv_vadd_vv_i32m1(vs, vlv, vl);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(total, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtot, vacc, vl);
        total = __riscv_vmv_x_s_i32m1_i32(vred);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arys + i), vzero, vl);
        __riscv_vse32_v_i32m1((int32_t *)(aryl + i), vzero, vl);

        i += (int)vl;
    }

    if (total == 0) {
        return 0;
    }

    int64_t sm = 0;
    int64_t l = 0;

    for (int d = 0; d < 10; ++d) {
        int32_t c = cnts_s[d];
        if (c <= 0) continue;

        int64_t pow10 = 1;
        int64_t base = 10;
        uint32_t e = (uint32_t)c;
        while (e) {
            if (e & 1u) pow10 *= base;
            e >>= 1u;
            if (e) base *= base;
        }

        int64_t repunit = (pow10 - 1) / 9;
        sm = sm * pow10 + (int64_t)d * repunit;
    }

    for (int d = 9; d >= 0; --d) {
        int32_t c = cnts_l[d];
        if (c <= 0) continue;

        int64_t pow10 = 1;
        int64_t base = 10;
        uint32_t e = (uint32_t)c;
        while (e) {
            if (e & 1u) pow10 *= base;
            e >>= 1u;
            if (e) base *= base;
        }

        int64_t repunit = (pow10 - 1) / 9;
        l = l * pow10 + (int64_t)d * repunit;
    }

    return (int)(l - sm);
}

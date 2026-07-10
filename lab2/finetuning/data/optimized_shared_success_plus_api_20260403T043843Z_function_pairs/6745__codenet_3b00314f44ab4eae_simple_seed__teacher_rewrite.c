/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6745
 * Dataset record id: teacher::codenet_3b00314f44ab4eae_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b00314f44ab4eae_simple_seed
 * split: val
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
int total(const int *restrict card, int num) {
    int sum = 0;
    for (int i = 1; i <= num; ++i) {
        sum += card[i];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int total(const int *restrict card, int num)
{
    if (num <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)(card + 1);

    size_t vl = __riscv_vsetvl_e32m1((size_t)num);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (; i + (int)vl <= num; i += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t tmp = 0;
    __riscv_vse32_v_i32m1(&tmp, vred, 1);

    int sum = (int)tmp;
    for (; i < num; ++i) {
        sum += base[i];
    }
    return sum;
}

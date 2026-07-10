/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2331
 * Dataset record id: teacher::codenet_54a9d25381946941_simple_seed::grounded_direct_v1
 * sample_id: codenet_54a9d25381946941_simple_seed
 * split: train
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
int accumulate_scaled_digits(const int *arr, int length) {
    int ten = 1;
    for (int i = 1; i < length; i++) {
        ten *= 10;
    }
    int ans = 0;
    for (int i = 0; i < length; i++) {
        ans += arr[i] * ten;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_scaled_digits(const int *arr, int length)
{
    int ten = 1;
    for (int i = 1; i < length; i++) {
        ten *= 10;
    }

    if (length <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)arr;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vint32m1_t vm = __riscv_vmul_vx_i32m1(v, (int32_t)ten, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vm, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t tmp;
    __riscv_vse32_v_i32m1(&tmp, vsum, 1);
    return (int)tmp;
}

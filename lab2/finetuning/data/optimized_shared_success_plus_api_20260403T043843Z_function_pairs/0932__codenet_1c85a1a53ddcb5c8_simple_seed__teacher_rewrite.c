/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0932
 * Dataset record id: teacher::codenet_1c85a1a53ddcb5c8_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c85a1a53ddcb5c8_simple_seed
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
int newNum(int *arr, int l) {
    int sum = 0;
    for (int i = 0; i < l; ++i) {
        int v = arr[i];
        int y = v + 1;
        arr[i] = y;
        sum += y;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int newNum(int *arr, int l)
{
    if (l <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    if (l < (int)vlmax) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)l);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)arr, vl);
        vint32m1_t y = __riscv_vadd_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)arr, y, vl);

        vint32m1_t vsum =
            __riscv_vadd_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vl), y, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        int32_t sum0;
        __riscv_vse32_v_i32m1(&sum0, vred, 1);
        return (int)sum0;
    }

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    int i = 0;
    for (; i + (int)vlmax <= l; i += (int)vlmax) {
        size_t vl = vlmax;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t y = __riscv_vadd_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), y, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, y, vl);
    }

    int sum = 0;
    for (; i < l; ++i) {
        int y = arr[i] + 1;
        arr[i] = y;
        sum += y;
    }

    size_t vl = vlmax;
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int32_t sum0;
    __riscv_vse32_v_i32m1(&sum0, vred, 1);
    sum += (int)sum0;
    return sum;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1568
 * Dataset record id: teacher::codenet_37df4b5224c6e17e_simple_seed::grounded_direct_v1
 * sample_id: codenet_37df4b5224c6e17e_simple_seed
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
int sum(const int *restrict arr, int size) {
    int r = 0;
    for (int i = 0; i < size; ++i) {
        r += arr[i];
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum(const int *restrict arr, int size)
{
    if (size <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)arr;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)size);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i));
        const vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(
        vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t r = 0;
    __riscv_vse32_v_i32m1(&r, vsum, 1);
    return (int)r;
}

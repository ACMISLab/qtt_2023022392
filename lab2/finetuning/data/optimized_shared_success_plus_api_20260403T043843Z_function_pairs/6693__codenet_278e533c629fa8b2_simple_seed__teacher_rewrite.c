/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6693
 * Dataset record id: teacher::codenet_278e533c629fa8b2_simple_seed::grounded_direct_v1
 * sample_id: codenet_278e533c629fa8b2_simple_seed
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
int build_digit_vectors(int num, int m, int *restrict big, int *restrict small) {
    int a, b;
    a = b = 0;

    while (num > 0) {
        big[b] = num % 10;
        ++b;
        num /= 10;
    }

    for (int i = b; i < m; ++i) {
        big[i] = 0;
    }

    int size = (b < m) ? m : b;
    for (int i = 0; i < size; ++i) {
        small[i] = big[i];
    }

    (void)a;
    return size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_digit_vectors(int num, int m, int *restrict big, int *restrict small)
{
    int a, b;
    a = b = 0;

    while (num > 0) {
        big[b] = num % 10;
        ++b;
        num /= 10;
    }

    for (int i = b; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(big + i), vz, vl);
        i += (int)vl;
    }

    int size = (b < m) ? m : b;

    for (int i = 0; i < size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(big + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(small + i), v, vl);
        i += (int)vl;
    }

    (void)a;
    return size;
}

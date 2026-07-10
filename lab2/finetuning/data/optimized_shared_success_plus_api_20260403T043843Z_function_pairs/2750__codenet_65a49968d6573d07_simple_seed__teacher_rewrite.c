/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2750
 * Dataset record id: teacher::codenet_65a49968d6573d07_simple_seed::grounded_direct_v1
 * sample_id: codenet_65a49968d6573d07_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
void flip_row_bits(int p, int c, int a[][c]) {
    for (int i = 0; i < c; ++i) {
        a[p][i] = 1 - a[p][i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_row_bits(int p, int c, int a[][c])
{
    if (c <= 0) return;

    int *row = a[p];
    size_t n = (size_t)c;
    size_t i = 0;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        v = __riscv_vsub_vv_i32m1(vone, v, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row + i), v, vl);
        i += vl;
    }
}

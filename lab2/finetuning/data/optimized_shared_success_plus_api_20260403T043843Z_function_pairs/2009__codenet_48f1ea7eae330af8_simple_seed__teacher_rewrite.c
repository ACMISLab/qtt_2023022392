/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2009
 * Dataset record id: teacher::codenet_48f1ea7eae330af8_simple_seed::grounded_direct_v1
 * sample_id: codenet_48f1ea7eae330af8_simple_seed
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
void flip_row(int *a, int p, int c) {
    for (int i = 0; i < c; i++) {
        a[p * c + i] = 1 - a[p * c + i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_row(int *a, int p, int c)
{
    int offset = p * c;
    int i = 0;
    int32_t *row = (int32_t *)(a + offset);

    while (i < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
        vint32m1_t vy = __riscv_vrsub_vx_i32m1(vx, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row + i), vy, vl);
        i += (int)vl;
    }
}

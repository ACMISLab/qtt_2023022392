/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1720
 * Dataset record id: teacher::codenet_3d75647d2940f9c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d75647d2940f9c6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed(int map[restrict 21][21], int *restrict x, int *restrict y) {
    *x = 10;
    *y = 10;
    int *restrict flat = &map[0][0];
    for (int i = 0; i < 21 * 21; ++i) {
        flat[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int map[restrict 21][21], int *restrict x, int *restrict y)
{
    *x = 10;
    *y = 10;

    int32_t *restrict flat = (int32_t *)&map[0][0];
    const size_t n = (size_t)(21u * 21u);

    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flat + i, vzero, vl);
        i += vl;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2749
 * Dataset record id: teacher::codenet_65a2cde93569f246_simple_seed::grounded_direct_v1
 * sample_id: codenet_65a2cde93569f246_simple_seed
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
int search(int **field, int *x, int *y, int *nextx, int *nexty, int *next_size) {
    int i;
    int n = *next_size;
    (void)field;
    for (i = 0; i < n; ++i) {
        x[i] = nextx[i];
        y[i] = nexty[i];
    }
    *next_size = 0;
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(int **field, int *x, int *y, int *nextx, int *nexty, int *next_size)
{
    int n = *next_size;
    (void)field;

    if (n > 0) {
        size_t i = 0;
        const size_t nz = (size_t)n;
        while (i < nz) {
            size_t vl = __riscv_vsetvl_e32m1(nz - i);
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(nextx + i), vl);
            vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(nexty + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(x + i), vx, vl);
            __riscv_vse32_v_i32m1((int32_t *)(y + i), vy, vl);
            i += vl;
        }
    }

    *next_size = 0;
    return n;
}

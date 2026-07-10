/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6891
 * Dataset record id: teacher::codenet_7aacd54d9152b8e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_7aacd54d9152b8e8_simple_seed
 * split: val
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
void init(int cost[10][10], int *nTown) {
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            cost[i][j] = (i == j) ? 0 : 2147483647;
        }
    }
    *nTown = -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int cost[10][10], int *nTown)
{
    const int32_t inf = 2147483647;
    for (int i = 0; i < 10; ++i) {
        int32_t *row = (int32_t *)&cost[i][0];
        int j = 0;
        while (j < 10) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - j));
            vint32m1_t v = __riscv_vmv_v_x_i32m1(inf, vl);
            __riscv_vse32_v_i32m1(row + j, v, vl);
            j += (int)vl;
        }
        cost[i][i] = 0;
    }
    *nTown = -1;
}

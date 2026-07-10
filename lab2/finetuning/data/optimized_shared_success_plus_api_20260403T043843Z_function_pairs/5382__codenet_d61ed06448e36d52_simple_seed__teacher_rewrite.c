/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5382
 * Dataset record id: teacher::codenet_d61ed06448e36d52_simple_seed::grounded_direct_v1
 * sample_id: codenet_d61ed06448e36d52_simple_seed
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
void simple_seed(int H, int (*restrict score_grid)[5]) {
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < 5; ++j) {
            score_grid[i][j] = 0;
        }
    }
    for (int i = 0; i < H; ++i) {
        int max_cnt = 0, cnt = 0;
        (void)max_cnt;
        (void)cnt;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int H, int (*restrict score_grid)[5])
{
    for (int i = 0; i < H; ++i) {
        int32_t *row = (int32_t *)score_grid[i];
        int j = 0;
        while (j < 5) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - j));
            __riscv_vse32_v_i32m1(row + j, __riscv_vmv_v_x_i32m1(0, vl), vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < H; ++i) {
        int max_cnt = 0, cnt = 0;
        (void)max_cnt;
        (void)cnt;
    }
}

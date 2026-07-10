/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2711
 * Dataset record id: teacher::codenet_6425281fea4edc49_simple_seed::grounded_direct_v1
 * sample_id: codenet_6425281fea4edc49_simple_seed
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
void init_distance(int W, int H, int sx, int sy, int d[21][21]) {
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            d[i][j] = 1000000;
        }
    }
    d[sx][sy] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance(int W, int H, int sx, int sy, int d[21][21])
{
    const int32_t fill = 1000000;

    if (H > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)H);
        if (vlmax > 0) {
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(fill, vlmax);

            for (int i = 0; i < W; ++i) {
                int j = 0;
                for (; j + (int)vlmax <= H; j += (int)vlmax) {
                    __riscv_vse32_v_i32m1((int32_t *)&d[i][j], vfill, vlmax);
                }
                if (j < H) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(H - j));
                    vint32m1_t vfill_tail = __riscv_vmv_v_x_i32m1(fill, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&d[i][j], vfill_tail, vl);
                }
            }
        }
    }

    d[sx][sy] = 0;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1909
 * Dataset record id: teacher::codenet_444f4f16d92b3df5_simple_seed::grounded_direct_v1
 * sample_id: codenet_444f4f16d92b3df5_simple_seed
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
void init_map(int H, int W, int N, int *map) {
    (void)N;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            map[i * W + j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_map(int H, int W, int N, int *map)
{
    (void)N;

    if (H <= 0 || W <= 0) return;

    int32_t *row = (int32_t *)map;
    for (int i = 0; i < H; ++i, row += W) {
        int j = 0;
        while (j < W) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + j, vz, vl);
            j += (int)vl;
        }
    }
}

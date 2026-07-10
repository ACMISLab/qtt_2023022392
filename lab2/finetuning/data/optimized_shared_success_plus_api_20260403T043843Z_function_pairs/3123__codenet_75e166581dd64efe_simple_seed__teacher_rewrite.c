/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3123
 * Dataset record id: teacher::codenet_75e166581dd64efe_simple_seed::grounded_direct_v1
 * sample_id: codenet_75e166581dd64efe_simple_seed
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
void init_distance(int W, int H, int d[W + 1][H + 1], int INF)
{
    for (int i = 1; i <= W; ++i) {
        for (int j = 1; j <= H; ++j) {
            d[i][j] = INF;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance(int W, int H, int d[W + 1][H + 1], int INF)
{
    if (W <= 0 || H <= 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)H);
    const vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)INF, vlmax);

    for (int i = 1; i <= W; ++i) {
        int32_t *row = (int32_t *)&d[i][1];
        int remaining = H;

        while (remaining >= (int)vlmax) {
            __riscv_vse32_v_i32m1(row, vinf, vlmax);
            row += vlmax;
            remaining -= (int)vlmax;
        }
        if (remaining) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            __riscv_vse32_v_i32m1(row, vinf, vl);
        }
    }
}

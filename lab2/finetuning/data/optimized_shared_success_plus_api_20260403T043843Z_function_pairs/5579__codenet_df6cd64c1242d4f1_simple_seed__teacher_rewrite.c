/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5579
 * Dataset record id: teacher::codenet_df6cd64c1242d4f1_simple_seed::grounded_direct_v1
 * sample_id: codenet_df6cd64c1242d4f1_simple_seed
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
int init_grid_and_seed(int *r, int H, int W, int a, int sx, int sy) {
    int i;
    for (i = 0; i < H * W; ++i) {
        r[i] = a;
    }
    return sx * W + sy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_grid_and_seed(int *r, int H, int W, int a, int sx, int sy)
{
    const int seed = sx * W + sy;
    const int n = H * W;
    if (n <= 0) return seed;

    size_t i = 0;
    const size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m1(nn - i);
        vint32m1_t va = __riscv_vmv_v_x_i32m1(a, vl);
        __riscv_vse32_v_i32m1(r + i, va, vl);
        i += vl;
    }
    return seed;
}

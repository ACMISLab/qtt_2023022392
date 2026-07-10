/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6392
 * Dataset record id: teacher::codenet_a884a892533b86c4_simple_seed::skeleton_first_v1
 * sample_id: codenet_a884a892533b86c4_simple_seed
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
void init_distance_map(int H, int W, int *d, int inf, int start_i, int start_j)
{
    int n = H * W;
    for (int i = 0; i < n; ++i)
    {
        d[i] = inf;
    }
    if ((unsigned)start_i < (unsigned)H && (unsigned)start_j < (unsigned)W)
    {
        d[start_i * W + start_j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_map(int H, int W, int *d, int inf, int start_i, int start_j)
{
    int n = H * W;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vinf_max = __riscv_vmv_v_x_i32m1((int32_t)inf, vlmax);

        size_t i = 0;
        for (; i + vlmax <= (size_t)n; i += vlmax) {
            __riscv_vse32_v_i32m1((int32_t *)d + i, vinf_max, vlmax);
        }
        if (i < (size_t)n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)d + i, vinf, vl);
        }
    }

    if ((unsigned)start_i < (unsigned)H && (unsigned)start_j < (unsigned)W)
    {
        d[start_i * W + start_j] = 0;
    }
}

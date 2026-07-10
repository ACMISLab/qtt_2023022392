/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5309
 * Dataset record id: teacher::codenet_d318a14ab64558d6_simple_seed::grounded_direct_v1
 * sample_id: codenet_d318a14ab64558d6_simple_seed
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
int bfs(int h, int w, int sy, int sx, int *check, int inf) {
    for (int i = 0; i < h * w; i++) {
        check[i] = inf;
    }
    check[sy * w + sx] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int h, int w, int sy, int sx, int *check, int inf)
{
    int n = h * w;
    if (n > 0) {
        size_t total = (size_t)n;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)inf, vlmax);

        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            __riscv_vse32_v_i32m1((int32_t *)check + idx, vfill, vl);
            idx += vl;
        }
    }
    check[sy * w + sx] = 0;
    return 0;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2616
 * Dataset record id: teacher::codenet_5f1da9ae042900a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_5f1da9ae042900a8_simple_seed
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
void bfs_init_distance(int h, int w, int ai, int aj, int *d, int inf) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            d[i * w + j] = inf;
        }
    }
    d[ai * w + aj] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs_init_distance(int h, int w, int ai, int aj, int *d, int inf)
{
    size_t n = (size_t)h * (size_t)w;
    int32_t *pd = (int32_t *)d;

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - idx);
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8(pd + idx, v, vl);
        idx += vl;
    }

    d[ai * w + aj] = 0;
}

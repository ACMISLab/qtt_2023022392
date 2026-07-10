/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1605
 * Dataset record id: teacher::codenet_395280258e9b1597_simple_seed::grounded_direct_v1
 * sample_id: codenet_395280258e9b1597_simple_seed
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
void bfs_init_check(int h, int w, int *check, int inf) {
    for (int i = 0; i < h * w; ++i) {
        check[i] = inf;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs_init_check(int h, int w, int *check, int inf)
{
    int n = h * w;
    if (n <= 0) return;

    int32_t *base = (int32_t *)check;
    size_t idx = 0;
    size_t total = (size_t)n;
    int32_t fill = (int32_t)inf;

    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - idx);
        vint32m8_t vfill = __riscv_vmv_v_x_i32m8(fill, vl);
        __riscv_vse32_v_i32m8(base + idx, vfill, vl);
        idx += vl;
    }
}

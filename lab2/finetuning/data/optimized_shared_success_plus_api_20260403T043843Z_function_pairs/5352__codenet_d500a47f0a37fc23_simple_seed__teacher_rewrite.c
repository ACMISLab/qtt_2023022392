/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5352
 * Dataset record id: teacher::codenet_d500a47f0a37fc23_simple_seed::grounded_direct_v1
 * sample_id: codenet_d500a47f0a37fc23_simple_seed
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
int bfs(int num, int h, int w, int *d, int inf) {
    int i;
    int total = h * w;
    for (i = 0; i < total; ++i) {
        d[i] = inf;
    }
    if (num >= 0 && num < total) {
        d[num] = 0;
        return 0;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int num, int h, int w, int *d, int inf)
{
    int total = h * w;
    int i = 0;
    int32_t *pd = (int32_t *)d;

    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8(pd + i, v, vl);
        i += (int)vl;
    }

    if (num >= 0 && num < total) {
        d[num] = 0;
        return 0;
    }
    return -1;
}

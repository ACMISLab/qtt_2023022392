/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2302
 * Dataset record id: teacher::codenet_5397e960fc58117b_simple_seed::grounded_direct_v1
 * sample_id: codenet_5397e960fc58117b_simple_seed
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
int bfs(int s, int h, int w, int inf, const int *a, int *d) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        d[i] = inf;
    }
    d[a[2 * s] * w + a[2 * s + 1]] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int s, int h, int w, int inf, const int *a, int *d)
{
    size_t total = (size_t)h * (size_t)w;
    int32_t *dp = (int32_t *)d;

    size_t i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1(dp + i, vinf, vl);
        i += vl;
    }

    int x = a[2 * s];
    int y = a[2 * s + 1];
    d[x * w + y] = 0;
    return 0;
}

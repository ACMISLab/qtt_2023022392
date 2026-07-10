/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3444
 * Dataset record id: teacher::codenet_82b549d505bda916_simple_seed::grounded_direct_v1
 * sample_id: codenet_82b549d505bda916_simple_seed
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
int bfs(int *d, int h, int w, int inf) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        d[i] = inf;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int *d, int h, int w, int inf)
{
    int n = h * w;
    if (n <= 0) return 0;

    int32_t *p = (int32_t *)d;
    size_t remaining = (size_t)n;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1(p, v, vl);
        p += vl;
        remaining -= vl;
    }
    return 0;
}

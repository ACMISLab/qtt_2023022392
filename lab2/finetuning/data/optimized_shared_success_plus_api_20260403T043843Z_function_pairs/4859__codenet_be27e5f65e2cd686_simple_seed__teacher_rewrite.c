/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4859
 * Dataset record id: teacher::codenet_be27e5f65e2cd686_simple_seed::grounded_direct_v1
 * sample_id: codenet_be27e5f65e2cd686_simple_seed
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
int bfs_seed(int *dis, int w, int h, int inf, int sx, int sy) {
    int n = w * h;
    int i;
    for (i = 0; i < n; ++i) {
        dis[i] = inf;
    }
    if (sx < 0 || sx >= w || sy < 0 || sy >= h) {
        return -1;
    }
    dis[sy * w + sx] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_seed(int *dis, int w, int h, int inf, int sx, int sy)
{
    int n = w * h;
    int i = 0;
    int32_t *p = (int32_t *)dis;
    int32_t inf32 = (int32_t)inf;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf32, vl);
        __riscv_vse32_v_i32m1(p + i, vinf, vl);
        i += (int)vl;
    }

    if (sx < 0 || sx >= w || sy < 0 || sy >= h) {
        return -1;
    }
    dis[sy * w + sx] = 0;
    return 0;
}

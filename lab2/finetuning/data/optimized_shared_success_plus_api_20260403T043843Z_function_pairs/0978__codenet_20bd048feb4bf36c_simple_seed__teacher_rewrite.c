/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0978
 * Dataset record id: teacher::codenet_20bd048feb4bf36c_simple_seed::grounded_direct_v1
 * sample_id: codenet_20bd048feb4bf36c_simple_seed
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
int bfs(int x, int y, int c, int h, int w, int *dis) {
    int maxn = h * w + 1;
    int i;
    for (i = 0; i < h * w; i++) {
        dis[i] = maxn;
    }
    if (x < 0 || x >= h || y < 0 || y >= w) {
        return -1;
    }
    dis[x * w + y] = 0;
    return c + '0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int x, int y, int c, int h, int w, int *dis)
{
    int hw = h * w;
    int maxn = hw + 1;

    if (hw > 0) {
        size_t remaining = (size_t)hw;
        int32_t *p = (int32_t *)dis;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)maxn, vl);
            __riscv_vse32_v_i32m8(p, v, vl);
            p += vl;
            remaining -= vl;
        }
    }

    if (x < 0 || x >= h || y < 0 || y >= w) {
        return -1;
    }

    dis[x * w + y] = 0;
    return c + '0';
}

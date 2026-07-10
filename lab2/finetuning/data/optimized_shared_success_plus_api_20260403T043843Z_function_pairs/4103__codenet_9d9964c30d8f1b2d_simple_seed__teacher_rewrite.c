/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4103
 * Dataset record id: teacher::codenet_9d9964c30d8f1b2d_simple_seed::grounded_direct_v1
 * sample_id: codenet_9d9964c30d8f1b2d_simple_seed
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
int bfs(int *cost, int h, int w, int st, int en) {
    int i;
    int total = h * w;
    int inf = 1000000000;
    for (i = 0; i < total; ++i) {
        cost[i] = inf;
    }
    cost[st] = 0;
    return cost[en];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int *cost, int h, int w, int st, int en)
{
    int total = h * w;
    int inf = 1000000000;

    if (total > 0) {
        int32_t *p = (int32_t *)cost;
        size_t remaining = (size_t)total;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
            __riscv_vse32_v_i32m8(p, v, vl);
            p += vl;
            remaining -= vl;
        }
    }

    cost[st] = 0;
    return cost[en];
}

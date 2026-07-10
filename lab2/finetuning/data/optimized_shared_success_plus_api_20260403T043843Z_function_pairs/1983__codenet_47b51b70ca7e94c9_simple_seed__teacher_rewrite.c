/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1983
 * Dataset record id: teacher::codenet_47b51b70ca7e94c9_simple_seed::grounded_direct_v1
 * sample_id: codenet_47b51b70ca7e94c9_simple_seed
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
void init_bfs_state(int H, int W, int *d, int INF, int si, int sj) {
    int total = H * W;
    for (int i = 0; i < total; i++) {
        d[i] = INF;
    }
    d[si * W + sj] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_bfs_state(int H, int W, int *d, int INF, int si, int sj)
{
    int total = H * W;
    int remain = total;
    int32_t *dp = (int32_t *)d;
    while (remain > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
        __riscv_vse32_v_i32m1(dp, vfill, vl);
        dp += (int)vl;
        remain -= (int)vl;
    }
    d[si * W + sj] = 0;
}

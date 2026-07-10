/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1937
 * Dataset record id: teacher::codenet_456f82071ac3f7b6_simple_seed::grounded_direct_v1
 * sample_id: codenet_456f82071ac3f7b6_simple_seed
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
void push_neighbors8(int now_y, int now_x,
                     const int next[restrict static 8][2],
                     int *restrict que_y, int *restrict que_x,
                     int *restrict tail) {
    int t = *tail;
    for (int i = 0; i < 8; ++i) {
        int ny = now_y + next[i][0];
        int nx = now_x + next[i][1];
        que_y[t] = ny;
        que_x[t] = nx;
        ++t;
    }
    *tail = t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void push_neighbors8(int now_y, int now_x, const int next[restrict static 8][2], int *restrict que_y, int *restrict que_x, int *restrict tail)
{
    int t = *tail;

    int32_t *qy = (int32_t *)que_y;
    int32_t *qx = (int32_t *)que_x;

    size_t idx = 0;
    size_t base = (size_t)t;
    const ptrdiff_t stride_bytes = (ptrdiff_t)sizeof(next[0]);
    while (idx < 8) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - idx));
        vint32m1_t vy = __riscv_vlse32_v_i32m1((const int32_t *)&next[idx][0], stride_bytes, vl);
        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)&next[idx][1], stride_bytes, vl);
        vy = __riscv_vadd_vx_i32m1(vy, (int32_t)now_y, vl);
        vx = __riscv_vadd_vx_i32m1(vx, (int32_t)now_x, vl);
        __riscv_vse32_v_i32m1(qy + base + idx, vy, vl);
        __riscv_vse32_v_i32m1(qx + base + idx, vx, vl);
        idx += vl;
    }

    *tail = t + 8;
}

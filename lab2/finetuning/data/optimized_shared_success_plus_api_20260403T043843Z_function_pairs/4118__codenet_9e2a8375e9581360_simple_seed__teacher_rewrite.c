/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4118
 * Dataset record id: teacher::codenet_9e2a8375e9581360_simple_seed::grounded_direct_v1
 * sample_id: codenet_9e2a8375e9581360_simple_seed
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
void init_dist_and_queue(int h, int w, int d[h][w], const int st[2], int q[][2], int *q_tail)
{
    int i, j;
    for (i = 0; i < h; ++i) {
        for (j = 0; j < w; ++j) {
            d[i][j] = -1;
        }
    }
    q[0][0] = st[0];
    q[0][1] = st[1];
    *q_tail = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist_and_queue(int h, int w, int d[h][w], const int st[2], int q[][2], int *q_tail)
{
    for (int i = 0; i < h; ++i) {
        int j = 0;
        int32_t *row = (int32_t *)d[i];
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(w - j));
            vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8((int32_t)-1, vl);
            __riscv_vse32_v_i32m8(row + j, vneg1, vl);
            j += (int)vl;
        }
    }
    q[0][0] = st[0];
    q[0][1] = st[1];
    *q_tail = 1;
}

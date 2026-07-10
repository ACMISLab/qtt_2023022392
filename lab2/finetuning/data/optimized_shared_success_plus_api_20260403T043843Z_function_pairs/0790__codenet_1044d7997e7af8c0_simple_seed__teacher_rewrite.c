/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0790
 * Dataset record id: teacher::codenet_1044d7997e7af8c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_1044d7997e7af8c0_simple_seed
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
int init_grid_and_queue(int *d, int h, int w, int sx, int sy, int *queue_xy) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        d[i] = 0;
    }
    queue_xy[0] = sx;
    queue_xy[1] = sy;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_grid_and_queue(int *d, int h, int w, int sx, int sy, int *queue_xy)
{
    int n = h * w;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v0 = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), v0, vl);
        i += (int)vl;
    }

    queue_xy[0] = sx;
    queue_xy[1] = sy;
    return 1;
}

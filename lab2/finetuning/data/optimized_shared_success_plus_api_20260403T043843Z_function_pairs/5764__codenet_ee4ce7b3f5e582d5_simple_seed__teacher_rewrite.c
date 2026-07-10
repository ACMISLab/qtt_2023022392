/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5764
 * Dataset record id: teacher::codenet_ee4ce7b3f5e582d5_simple_seed::grounded_direct_v1
 * sample_id: codenet_ee4ce7b3f5e582d5_simple_seed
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
int init_distance_and_queue(int h, int w, int *d, int sx, int sy, int *q) {
    int i;
    int n = h * w;
    for (i = 0; i < n; ++i) {
        d[i] = 1000000;
    }
    q[0] = sy * w + sx;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_and_queue(int h, int w, int *d, int sx, int sy, int *q)
{
    int n = h * w;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vfill = __riscv_vmv_v_x_i32m8(1000000, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), vfill, vl);
        i += (int)vl;
    }
    q[0] = sy * w + sx;
    return 1;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5439
 * Dataset record id: teacher::codenet_d85f53111ed16983_simple_seed::grounded_direct_v1
 * sample_id: codenet_d85f53111ed16983_simple_seed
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
int init_step_grid(int h, int w, int *step, int inf, int start_x, int start_y) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        step[i] = inf;
    }
    if (start_x < 0 || start_x >= h || start_y < 0 || start_y >= w) {
        return 0;
    }
    step[start_x * w + start_y] = 0;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_step_grid(int h, int w, int *step, int inf, int start_x, int start_y)
{
    int total = h * w;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(step + i), vfill, vl);
        i += (int)vl;
    }

    if (start_x < 0 || start_x >= h || start_y < 0 || start_y >= w) {
        return 0;
    }

    step[start_x * w + start_y] = 0;
    return 1;
}

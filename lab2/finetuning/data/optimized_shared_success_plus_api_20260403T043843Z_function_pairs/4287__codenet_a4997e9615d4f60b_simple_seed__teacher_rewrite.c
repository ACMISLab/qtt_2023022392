/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4287
 * Dataset record id: teacher::codenet_a4997e9615d4f60b_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4997e9615d4f60b_simple_seed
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
void init_map_and_queue(int *map_second, int h, int w, int *q, int *q_size, int start) {
    for (int i = 0; i < h * w; ++i) {
        map_second[i] = 0;
    }
    while (*q_size > 0) {
        --(*q_size);
    }
    q[0] = start;
    *q_size = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_map_and_queue(int *map_second, int h, int w, int *q, int *q_size, int start)
{
    int total = h * w;
    if (total > 0) {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(map_second + i), vz, vl);
            i += (int)vl;
        }
    }

    q[0] = start;
    *q_size = 1;
}

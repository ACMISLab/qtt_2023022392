/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0830
 * Dataset record id: teacher::codenet_12ff09f7ea4a4c66_simple_seed::grounded_direct_v1
 * sample_id: codenet_12ff09f7ea4a4c66_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void clear_queue_and_set_start_x(int *q_data, int *q_size, int xs, int *start_x_out) {
    while (*q_size > 0) {
        q_data[*q_size - 1] = 0;
        --(*q_size);
    }
    start_x_out[0] = xs;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_queue_and_set_start_x(int *q_data, int *q_size, int xs, int *start_x_out)
{
    int n = *q_size;
    if (n > 0) {
        int alias_q_size = 0;
        if (q_data != (int *)0) {
            uintptr_t base = (uintptr_t)q_data;
            uintptr_t end = base + (uintptr_t)n * (uintptr_t)sizeof(int);
            uintptr_t qs = (uintptr_t)q_size;
            alias_q_size = (qs >= base && qs < end);
        }

        if (alias_q_size) {
            while (*q_size > 0) {
                q_data[*q_size - 1] = 0;
                --(*q_size);
            }
        } else {
            int32_t *p = (int32_t *)q_data;
            size_t remaining = (size_t)n;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m8(remaining);
                vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
                __riscv_vse32_v_i32m8(p, vz, vl);
                p += vl;
                remaining -= vl;
            }
            *q_size = 0;
        }
    }
    start_x_out[0] = xs;
}

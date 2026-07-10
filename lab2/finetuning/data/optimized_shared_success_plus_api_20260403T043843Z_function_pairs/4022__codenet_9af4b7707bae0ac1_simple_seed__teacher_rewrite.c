/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4022
 * Dataset record id: teacher::codenet_9af4b7707bae0ac1_simple_seed::grounded_direct_v1
 * sample_id: codenet_9af4b7707bae0ac1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void move(unsigned char *jewels, int start_idx, int step, int dist){
    jewels[start_idx] = 0;
    for (int i = 0; i < dist; ++i) {
        start_idx += step;
        jewels[start_idx] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move(unsigned char *jewels, int start_idx, int step, int dist)
{
    jewels[start_idx] = (unsigned char)0;
    if (dist <= 0) {
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step;
    unsigned char *p = jewels + (ptrdiff_t)start_idx + byte_stride;
    int remaining = dist;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
        __riscv_vsse8_v_u8m8((uint8_t *)p, byte_stride, vz, vl);
        p += (ptrdiff_t)vl * byte_stride;
        remaining -= (int)vl;
    }
}

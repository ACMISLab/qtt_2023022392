/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7135
 * Dataset record id: teacher::codenet_e179850128b85152_simple_seed::grounded_direct_v1
 * sample_id: codenet_e179850128b85152_simple_seed
 * split: val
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
void init_room(int *room, int max, int *cnt) {
    int i;
    int total = max * max;
    for (i = 0; i < total; ++i) {
        room[i] = 0;
    }
    *cnt = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_room(int *room, int max, int *cnt)
{
    int total = max * max;

    if (total > 0) {
        int32_t *p = (int32_t *)room;
        size_t remaining = (size_t)total;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            __riscv_vse32_v_i32m1(p, __riscv_vmv_v_x_i32m1(0, vl), vl);
            p += vl;
            remaining -= vl;
        }
    }

    *cnt = 0;
}

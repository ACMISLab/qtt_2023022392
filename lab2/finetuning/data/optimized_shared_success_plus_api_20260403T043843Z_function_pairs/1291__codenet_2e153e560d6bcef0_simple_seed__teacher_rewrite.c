/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1291
 * Dataset record id: teacher::codenet_2e153e560d6bcef0_simple_seed::grounded_direct_v1
 * sample_id: codenet_2e153e560d6bcef0_simple_seed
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
void init(int size, int *p, int *r) {
    for (int i = 0; i < size; ++i) {
        p[i] = i;
        r[i] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int size, int *p, int *r)
{
    if (size <= 0) {
        return;
    }

    for (int i = 0; i < size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i));
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)i, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(p + i), vidx, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(r + i), __riscv_vmv_v_x_u32m1(1, vl), vl);
        i += (int)vl;
    }
}

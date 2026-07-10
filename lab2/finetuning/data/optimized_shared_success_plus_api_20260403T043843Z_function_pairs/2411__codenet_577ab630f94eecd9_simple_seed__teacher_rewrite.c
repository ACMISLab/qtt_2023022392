/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2411
 * Dataset record id: teacher::codenet_577ab630f94eecd9_simple_seed::grounded_direct_v1
 * sample_id: codenet_577ab630f94eecd9_simple_seed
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
void eratos(int *is_Prime, int max) {
    if (max > 0) is_Prime[0] = 0;
    if (max > 1) is_Prime[1] = 0;
    for (int i = 2; i < max; ++i) {
        is_Prime[i] = (i == 2) || (i & 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int *is_Prime, int max)
{
    if (max > 0) is_Prime[0] = 0;
    if (max > 1) is_Prime[1] = 0;
    if (max <= 2) {
        return;
    }

    int32_t *dst = (int32_t *)is_Prime;
    dst[2] = 1;

    for (int i = 3; i < max;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vparity = __riscv_vand_vx_u32m1(vid, 1, vl);
        vparity = __riscv_vxor_vx_u32m1(vparity, (uint32_t)(i & 1), vl);
        __riscv_vse32_v_i32m1(dst + i, __riscv_vreinterpret_v_u32m1_i32m1(vparity), vl);
        i += (int)vl;
    }
}

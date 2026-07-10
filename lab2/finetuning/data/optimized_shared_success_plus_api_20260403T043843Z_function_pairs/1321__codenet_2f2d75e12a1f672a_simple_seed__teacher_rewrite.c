/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1321
 * Dataset record id: teacher::codenet_2f2d75e12a1f672a_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f2d75e12a1f672a_simple_seed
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
void simple_seed(_Bool *restrict vec, int size)
{
    for (int i = 0; i <= size; ++i) {
        vec[i] = 0;
    }
    for (int i = 1; i <= size; i += 2) {
        vec[i] = 1;
    }
    if (size >= 1) {
        vec[1] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(_Bool *restrict vec, int size)
{
    if (size < 0) {
        return;
    }

    unsigned char *dst = (unsigned char *)vec;
    size_t n = (size_t)size + 1u;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        vuint8m8_t vid = __riscv_vid_v_u8m8(vl);
        vuint8m8_t v = __riscv_vand_vx_u8m8(vid, 1, vl);
        if (i & 1u) {
            v = __riscv_vxor_vx_u8m8(v, 1, vl);
        }
        __riscv_vse8_v_u8m8(dst + i, v, vl);
        i += vl;
    }

    if (size >= 1) {
        vec[1] = 0;
    }
}

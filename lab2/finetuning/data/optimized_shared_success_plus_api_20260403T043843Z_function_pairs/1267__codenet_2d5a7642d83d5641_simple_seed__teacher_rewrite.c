/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1267
 * Dataset record id: teacher::codenet_2d5a7642d83d5641_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d5a7642d83d5641_simple_seed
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
void init_parity_flags(_Bool *restrict vec, int size)
{
    for (int i = 0; i <= size; i += 2) {
        vec[i] = 0;
    }
    for (int i = 1; i <= size; i += 2) {
        vec[i] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_parity_flags(_Bool *restrict vec, int size)
{
    if (size < 0) {
        return;
    }

    size_t count = (size_t)(unsigned int)size + 1u;
    unsigned char *out = (unsigned char *)(void *)vec;

    for (size_t i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e8m1(count - i);
        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t vpar = __riscv_vand_vx_u8m1(vid, 1u, vl);
        if (i & 1u) {
            vpar = __riscv_vxor_vx_u8m1(vpar, 1u, vl);
        }
        __riscv_vse8_v_u8m1(out + i, vpar, vl);
        i += vl;
    }
}

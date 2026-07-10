/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5818
 * Dataset record id: teacher::codenet_f39b7867d0081691_simple_seed::grounded_direct_v1
 * sample_id: codenet_f39b7867d0081691_simple_seed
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
void setFlipStatus(unsigned int p, int r, _Bool *flip_pattern) {
    for (int i = 0; i < r; ++i) {
        flip_pattern[i] = (p & (1u << i)) != 0u;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void setFlipStatus(unsigned int p, int r, _Bool *flip_pattern)
{
    if (r <= 0) {
        return;
    }

    uint8_t *out = (uint8_t *)(void *)flip_pattern;

    const size_t vl = __riscv_vsetvl_e8m1(8);
    const vuint8m1_t vid = __riscv_vid_v_u8m1(vl);

    for (int i = 0; i < r; i += 8) {
        const int remaining = r - i;
        const uint8_t chunk = (uint8_t)(p >> (unsigned)i);

        const vuint8m1_t vp = __riscv_vmv_v_x_u8m1(chunk, vl);
        const vuint8m1_t vsh = __riscv_vsrl_vv_u8m1(vp, vid, vl);
        const vuint8m1_t vbits = __riscv_vand_vx_u8m1(vsh, (uint8_t)1, vl);

        if (remaining >= 8) {
            __riscv_vse8_v_u8m1(out + i, vbits, vl);
        } else {
            const vbool8_t m = __riscv_vmsltu_vx_u8m1_b8(vid, (uint8_t)remaining, vl);
            __riscv_vse8_v_u8m1_m(m, out + i, vbits, vl);
        }
    }
}

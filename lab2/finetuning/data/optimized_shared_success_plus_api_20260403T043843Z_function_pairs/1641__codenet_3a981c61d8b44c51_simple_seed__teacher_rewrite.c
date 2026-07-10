/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1641
 * Dataset record id: teacher::codenet_3a981c61d8b44c51_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a981c61d8b44c51_simple_seed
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
void build_alnum_lookup(char *str) {
    for (int i = 0; i <= 127; ++i) {
        if ((i >= 'a' && i <= 'z') || (i >= 'A' && i <= 'Z') || (i >= '0' && i <= '9')) {
            *(str + i) = (char)i;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_alnum_lookup(char *str)
{
    int i = 0;
    while (i < 128) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(128 - i));

        vuint8m1_t vidx = __riscv_vadd_vx_u8m1(__riscv_vid_v_u8m1(vl), (uint8_t)i, vl);

        vbool8_t mal = __riscv_vmsleu_vx_u8m1_b8(
            __riscv_vsub_vx_u8m1(vidx, (uint8_t)'a', vl), (uint8_t)('z' - 'a'), vl);

        vbool8_t mau = __riscv_vmsleu_vx_u8m1_b8(
            __riscv_vsub_vx_u8m1(vidx, (uint8_t)'A', vl), (uint8_t)('Z' - 'A'), vl);

        vbool8_t md = __riscv_vmsleu_vx_u8m1_b8(
            __riscv_vsub_vx_u8m1(vidx, (uint8_t)'0', vl), (uint8_t)('9' - '0'), vl);

        vbool8_t m = __riscv_vmor_mm_b8(__riscv_vmor_mm_b8(mal, mau, vl), md, vl);

        __riscv_vse8_v_u8m1_m(m, (uint8_t *)str + i, vidx, vl);

        i += (int)vl;
    }
}

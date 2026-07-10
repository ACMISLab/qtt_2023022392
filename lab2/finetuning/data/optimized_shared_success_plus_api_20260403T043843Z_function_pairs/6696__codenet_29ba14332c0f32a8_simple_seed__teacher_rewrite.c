/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6696
 * Dataset record id: teacher::codenet_29ba14332c0f32a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_29ba14332c0f32a8_simple_seed
 * split: val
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
void init(unsigned char done[21][21], unsigned char map[21][21], int s[21][21]) {
    for (int i = 0; i < 21; ++i) {
        for (int j = 0; j < 21; ++j) {
            done[i][j] = 0;
            map[i][j] = 0;
            s[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(unsigned char done[21][21], unsigned char map[21][21], int s[21][21])
{
    for (int i = 0; i < 21; ++i) {
        unsigned char *pd = &done[i][0];
        unsigned char *pm = &map[i][0];
        size_t rem8 = 21;
        while (rem8) {
            size_t vl8 = __riscv_vsetvl_e8m1(rem8);
            vuint8m1_t vz8 = __riscv_vmv_v_x_u8m1(0, vl8);
            __riscv_vse8_v_u8m1((uint8_t *)pd, vz8, vl8);
            __riscv_vse8_v_u8m1((uint8_t *)pm, vz8, vl8);
            pd += vl8;
            pm += vl8;
            rem8 -= vl8;
        }

        int32_t *ps = (int32_t *)(void *)&s[i][0];
        size_t rem32 = 21;
        while (rem32) {
            size_t vl32 = __riscv_vsetvl_e32m1(rem32);
            vint32m1_t vz32 = __riscv_vmv_v_x_i32m1(0, vl32);
            __riscv_vse32_v_i32m1(ps, vz32, vl32);
            ps += vl32;
            rem32 -= vl32;
        }
    }
}

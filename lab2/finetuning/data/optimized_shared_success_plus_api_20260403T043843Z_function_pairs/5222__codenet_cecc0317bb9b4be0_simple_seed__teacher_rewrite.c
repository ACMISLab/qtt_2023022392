/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5222
 * Dataset record id: teacher::codenet_cecc0317bb9b4be0_simple_seed::grounded_direct_v1
 * sample_id: codenet_cecc0317bb9b4be0_simple_seed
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
void simple_seed(char str[9], char res[9]) {
    int tmp = 1;
    for (int i = 0; i < 8; i += 2) {
        res[i] -= '0';
        str[i] = res[i];
        str[i + 1] = res[i + 1];
    }
    str[8] = res[8];
    (void)tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(char str[9], char res[9])
{
    int tmp = 1;

    size_t vl4 = __riscv_vsetvl_e8m1(4);
    vuint8m1_t vid = __riscv_vid_v_u8m1(vl4);
    vuint8m1_t idx = __riscv_vsll_vx_u8m1(vid, 1, vl4);

    vint8m1_t even = __riscv_vluxei8_v_i8m1((const int8_t *)res, idx, vl4);
    even = __riscv_vsub_vx_i8m1(even, (int8_t)'0', vl4);
    __riscv_vsuxei8_v_i8m1((int8_t *)res, idx, even, vl4);

    size_t vl8 = __riscv_vsetvl_e8m1(8);
    vint8m1_t vres = __riscv_vle8_v_i8m1((const int8_t *)res, vl8);
    __riscv_vse8_v_i8m1((int8_t *)str, vres, vl8);
    str[8] = res[8];

    (void)tmp;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3834
 * Dataset record id: teacher::codenet_92ff57b003cead51_simple_seed::grounded_direct_v1
 * sample_id: codenet_92ff57b003cead51_simple_seed
 * split: train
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
void pad_stone_to_width10(int stone[restrict static 5][10], int size[restrict static 5]) {
    for (int i = 0; i < 5; ++i) {
        int len = size[i];
        for (int j = 0; j < 10 - len; ++j) {
            stone[i][len + j] = 0;
        }
        size[i] = 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pad_stone_to_width10(int stone[restrict static 5][10], int size[restrict static 5])
{
    for (int i = 0; i < 5; ++i) {
        int len = size[i];

        if (len < 10) {
            int32_t *dst = (int32_t *)&stone[i][len];
            size_t remaining = (size_t)(10 - len);
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(dst, vzero, vl);
        }

        size[i] = 10;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0783
 * Dataset record id: teacher::codenet_1004a77f32a321ed_simple_seed::grounded_direct_v1
 * sample_id: codenet_1004a77f32a321ed_simple_seed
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
void column_sum_after_row_flip(const int *a, int R, int C, unsigned int bit, int *out) {
    for (int j = 0; j < C; ++j) {
        int temp = 0;
        for (int i = 0; i < R; ++i) {
            int v = *(a + i * C + j);
            temp += (bit & (1u << i)) ? (1 - v) : v;
        }
        out[j] = temp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void column_sum_after_row_flip(const int *a, int R, int C, unsigned int bit, int *out)
{
    if (C <= 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    int j = 0;
    while (j < C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
        __riscv_vse32_v_i32m1((int32_t *)(out + j), vzero, vl);
        j += (int)vl;
    }

    for (int i = 0; i < R; ++i) {
        const int *row = a + i * C;
        int flip = (bit & (1u << i)) != 0;

        j = 0;
        if (flip) {
            while (j < C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
                vint32m1_t contrib = __riscv_vsub_vv_i32m1(vone, v, vl);

                vint32m1_t acc = __riscv_vle32_v_i32m1((const int32_t *)(out + j), vl);
                acc = __riscv_vadd_vv_i32m1(acc, contrib, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out + j), acc, vl);
                j += (int)vl;
            }
        } else {
            while (j < C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
                vint32m1_t acc = __riscv_vle32_v_i32m1((const int32_t *)(out + j), vl);
                acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out + j), acc, vl);
                j += (int)vl;
            }
        }
    }
}

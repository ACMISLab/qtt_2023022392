/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4234
 * Dataset record id: teacher::codenet_a2a944255d374be7_simple_seed::grounded_direct_v1
 * sample_id: codenet_a2a944255d374be7_simple_seed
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
void append_table_segment(int *restrict table, int row_stride, int *restrict sizes) {
    int s7 = sizes[7];
    int s8 = sizes[8];
    int s9 = sizes[9];

    table[7 * row_stride + s7] = 115;
    sizes[7] = s7 + 1;

    for (int k = 0; k < 6; ++k) {
        int row = 8 + k / 3;
        int col = k - 3 * (row - 8);
        int base = (row == 8) ? s8 : s9;
        table[row * row_stride + base + col] = 116 + k;
    }

    table[9 * row_stride + s9 + 3] = 122;
    sizes[8] = s8 + 3;
    sizes[9] = s9 + 4;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void append_table_segment(int *restrict table, int row_stride, int *restrict sizes)
{
    int s7 = sizes[7];
    int s8 = sizes[8];
    int s9 = sizes[9];

    table[7 * row_stride + s7] = 115;
    sizes[7] = s7 + 1;

    int32_t *t32 = (int32_t *)table;
    static const int32_t vals_row8[3] = {116, 117, 118};
    static const int32_t vals_row9[3] = {119, 120, 121};

    {
        int idx = 8 * row_stride + s8;
        int remaining = 3;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(vals_row8 + offset, vl);
            __riscv_vse32_v_i32m1(t32 + idx + offset, v, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    {
        int idx = 9 * row_stride + s9;
        int remaining = 3;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(vals_row9 + offset, vl);
            __riscv_vse32_v_i32m1(t32 + idx + offset, v, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    table[9 * row_stride + s9 + 3] = 122;
    sizes[8] = s8 + 3;
    sizes[9] = s9 + 4;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5700
 * Dataset record id: teacher::codenet_e879ea33b75a629c_simple_seed::grounded_direct_v1
 * sample_id: codenet_e879ea33b75a629c_simple_seed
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
void append_seed_values(int *restrict table, int *restrict len, int stride) {
    int p7 = len[7];
    table[7 * stride + p7] = 115;
    len[7] = p7 + 1;

    for (int i = 8; i <= 9; ++i) {
        int base = len[i];
        int row_offset = i * stride;
        for (int j = 0; j <= 2; ++j) {
            table[row_offset + base + j] = 116 + 3 * (i - 8) + j;
        }
        len[i] = base + 3;
    }

    int p9 = len[9];
    table[9 * stride + p9] = 122;
    len[9] = p9 + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void append_seed_values(int *restrict table, int *restrict len, int stride)
{
    size_t vl3 = __riscv_vsetvl_e32m1((size_t)3);
    int32_t idx_buf[3] = {0, 1, 2};
    vint32m1_t vidx = __riscv_vle32_v_i32m1(idx_buf, vl3);

    int p7 = len[7];
    table[7 * stride + p7] = 115;
    len[7] = p7 + 1;

    for (int i = 8; i <= 9; ++i) {
        int base = len[i];
        int row_offset = i * stride;
        int32_t start = (int32_t)(116 + 3 * (i - 8));
        vint32m1_t vvals = __riscv_vadd_vx_i32m1(vidx, start, vl3);
        __riscv_vse32_v_i32m1((int32_t *)(table + row_offset + base), vvals, vl3);
        len[i] = base + 3;
    }

    int p9 = len[9];
    table[9 * stride + p9] = 122;
    len[9] = p9 + 1;
}

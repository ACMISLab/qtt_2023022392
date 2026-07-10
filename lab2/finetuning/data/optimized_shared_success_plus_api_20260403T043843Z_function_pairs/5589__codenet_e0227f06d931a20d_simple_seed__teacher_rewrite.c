/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5589
 * Dataset record id: teacher::codenet_e0227f06d931a20d_simple_seed::grounded_direct_v1
 * sample_id: codenet_e0227f06d931a20d_simple_seed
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
void simple_seed_fill_table(int *restrict table, int *restrict len, int stride) {
    int i;
    int j;
    int idx;

    idx = len[1];
    table[1 * stride + idx] = 63;
    ++idx;
    table[1 * stride + idx] = 32;
    ++idx;
    len[1] = idx;

    for (i = 2; i <= 7; ++i) {
        idx = len[i];
        for (j = 0; j <= 2; ++j) {
            table[i * stride + idx] = 97 + 3 * (i - 2) + j;
            ++idx;
        }
        len[i] = idx;
    }

    idx = len[7];
    table[7 * stride + idx] = 115;
    ++idx;
    len[7] = idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fill_table(int *restrict table, int *restrict len, int stride)
{
    int idx = len[1];
    int *row = table + stride;
    row[idx++] = 63;
    row[idx++] = 32;
    len[1] = idx;

    const int32_t offs_buf[3] = {0, 1, 2};
    size_t vl3 = __riscv_vsetvl_e32m1((size_t)3);
    vint32m1_t voffs = __riscv_vle32_v_i32m1(offs_buf, vl3);

    row = table + 2 * stride;
    int base = 97;
    for (int i = 2; i <= 7; ++i, row += stride, base += 3) {
        int cur = len[i];
        vint32m1_t vvals = __riscv_vadd_vx_i32m1(voffs, (int32_t)base, vl3);
        __riscv_vse32_v_i32m1((int32_t *)(row + cur), vvals, vl3);
        len[i] = cur + 3;
    }

    idx = len[7];
    row = table + 7 * stride;
    row[idx++] = 115;
    len[7] = idx;
}

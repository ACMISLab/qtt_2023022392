/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2476
 * Dataset record id: teacher::codenet_59a277f82497df54_simple_seed::grounded_direct_v1
 * sample_id: codenet_59a277f82497df54_simple_seed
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
void simple_seed(int num, int row, int col, const _Bool *map, _Bool *tmp, void (*calu)(_Bool *))
{
    if (num == row) {
        return;
    }
    for (int i = 0; i < row; ++i) {
        for (int j = 0; j < col; ++j) {
            tmp[i * col + j] = map[i * col + j];
        }
    }
    calu(tmp);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int num, int row, int col, const _Bool *map, _Bool *tmp, void (*calu)(_Bool *))
{
    if (num == row) {
        return;
    }

    if (row > 0 && col > 0) {
        size_t total = (size_t)row * (size_t)col;
        size_t bytes = total * sizeof(*map);

        const uint8_t *src = (const uint8_t *)(const void *)map;
        uint8_t *dst = (uint8_t *)(void *)tmp;

        for (size_t i = 0; i < bytes; ) {
            size_t vl = __riscv_vsetvl_e8m1(bytes - i);
            vuint8m1_t v = __riscv_vle8_v_u8m1(src + i, vl);
            __riscv_vse8_v_u8m1(dst + i, v, vl);
            i += vl;
        }
    }

    calu(tmp);
}

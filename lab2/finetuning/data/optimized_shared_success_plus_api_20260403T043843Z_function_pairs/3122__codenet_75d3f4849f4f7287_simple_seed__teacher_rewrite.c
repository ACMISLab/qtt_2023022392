/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3122
 * Dataset record id: teacher::codenet_75d3f4849f4f7287_simple_seed::grounded_direct_v1
 * sample_id: codenet_75d3f4849f4f7287_simple_seed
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
void copy_then_calu(int row, int col, int num, const _Bool *map, _Bool *tmp, void (*calu)(_Bool *)) {
    if (num == row) return;
    for (int i = 0; i < row * col; ++i) {
        tmp[i] = map[i];
    }
    calu(tmp);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_then_calu(int row, int col, int num, const _Bool *map, _Bool *tmp, void (*calu)(_Bool *))
{
    if (num == row) return;

    int total = row * col;
    if (total > 0) {
        size_t nbytes = (size_t)total * sizeof(_Bool);
        const uint8_t *src = (const uint8_t *)(const void *)map;
        uint8_t *dst = (uint8_t *)(void *)tmp;

        size_t i = 0;
        while (i < nbytes) {
            size_t vl = __riscv_vsetvl_e8m8(nbytes - i);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src + i, vl);
            __riscv_vse8_v_u8m8(dst + i, v, vl);
            i += vl;
        }
    }

    calu(tmp);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1467
 * Dataset record id: teacher::codenet_34f3a8d45fc29741_simple_seed::grounded_direct_v1
 * sample_id: codenet_34f3a8d45fc29741_simple_seed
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
void sort_and_fill_min(int *restrict array, char *restrict min, int l)
{
    for (int i = 0; i < l - 1; ++i) {
        for (int j = i + 1; j < l; ++j) {
            int ai = array[i];
            int aj = array[j];
            int swap = ai > aj;
            array[i] = swap ? aj : ai;
            array[j] = swap ? ai : aj;
        }
    }
    for (int i = 0; i < l; ++i) {
        min[i] = (char)(array[i] + '0');
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort_and_fill_min(int *restrict array, char *restrict min, int l)
{
    for (int i = 0; i < l - 1; ++i) {
        for (int j = i + 1; j < l; ++j) {
            int ai = array[i];
            int aj = array[j];
            int swap = ai > aj;
            array[i] = swap ? aj : ai;
            array[j] = swap ? ai : aj;
        }
    }

    const uint8_t *src = (const uint8_t *)array;
    uint8_t *dst = (uint8_t *)min;
    ptrdiff_t stride_bytes = (ptrdiff_t)sizeof(int);

    int i = 0;
    while (i < l) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(l - i));
        vuint8m1_t v = __riscv_vlse8_v_u8m1(src + (size_t)i * (size_t)sizeof(int), stride_bytes, vl);
        v = __riscv_vadd_vx_u8m1(v, (uint8_t)'0', vl);
        __riscv_vse8_v_u8m1(dst + i, v, vl);
        i += (int)vl;
    }
}

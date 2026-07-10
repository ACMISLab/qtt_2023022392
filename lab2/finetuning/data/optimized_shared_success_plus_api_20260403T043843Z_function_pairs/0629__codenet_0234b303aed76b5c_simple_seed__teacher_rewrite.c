/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0629
 * Dataset record id: teacher::codenet_0234b303aed76b5c_simple_seed::grounded_direct_v1
 * sample_id: codenet_0234b303aed76b5c_simple_seed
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
void split_at_index(const char *restrict str, int size, int i, char *restrict first, char *restrict second) {
    int k = 0;
    int m = 0;
    for (int j = 0; j < i; ++j) {
        first[k++] = str[j];
    }
    for (int j = i; j < size; ++j) {
        second[m++] = str[j];
    }
    first[k] = '\0';
    second[m] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_at_index(const char *restrict str, int size, int i, char *restrict first, char *restrict second)
{
    const int len_first = i;
    int pos = 0;
    while (pos < len_first) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len_first - pos));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + pos), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(first + pos), v, vl);
        pos += (int)vl;
    }
    first[len_first] = '\0';

    const int len_second = size - i;
    pos = 0;
    const char *src2 = str + i;
    while (pos < len_second) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len_second - pos));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(src2 + pos), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(second + pos), v, vl);
        pos += (int)vl;
    }
    second[len_second] = '\0';
}

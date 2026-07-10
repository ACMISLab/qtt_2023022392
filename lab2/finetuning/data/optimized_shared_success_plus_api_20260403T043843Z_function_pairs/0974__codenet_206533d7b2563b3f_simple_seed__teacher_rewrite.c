/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0974
 * Dataset record id: teacher::codenet_206533d7b2563b3f_simple_seed::grounded_direct_v1
 * sample_id: codenet_206533d7b2563b3f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int build_removed_variant(const char *str, int size, int remove_idx, char *out) {
    if (!str || !out || size <= 0 || remove_idx < 0 || remove_idx >= size) return 0;
    int w = 0;
    for (int j = 0; j < size; ++j) {
        if (j != remove_idx) {
            out[w] = str[j];
            ++w;
        }
    }
    out[w] = '\0';
    return w;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_removed_variant(const char *str, int size, int remove_idx, char *out)
{
    if (!str || !out || size <= 0 || remove_idx < 0 || remove_idx >= size) return 0;

    int w = size - 1;
    const uint8_t *srcp = (const uint8_t *)str;
    uint8_t *dstp = (uint8_t *)out;

    int j = 0;
    while (j < remove_idx) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(remove_idx - j));
        vuint8m8_t v = __riscv_vle8_v_u8m8(srcp + j, vl);
        __riscv_vse8_v_u8m8(dstp + j, v, vl);
        j += (int)vl;
    }

    int src = remove_idx + 1;
    int dst = remove_idx;
    while (src < size) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(size - src));
        vuint8m8_t v = __riscv_vle8_v_u8m8(srcp + src, vl);
        __riscv_vse8_v_u8m8(dstp + dst, v, vl);
        src += (int)vl;
        dst += (int)vl;
    }

    out[w] = '\0';
    return w;
}

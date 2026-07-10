/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1797
 * Dataset record id: teacher::codenet_40691a4e8807b30e_simple_seed::grounded_direct_v1
 * sample_id: codenet_40691a4e8807b30e_simple_seed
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
void build_swapped_concat(const char *str, int n, int split, char *out) {
    for (int i = 0; i < n; ++i) {
        int src = i + split;
        if (src >= n) src -= n;
        out[i] = str[src];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_swapped_concat(const char *str, int n, int split, char *out)
{
    if (n <= 0) {
        return;
    }

    if (split == n) {
        split = 0;
    }

    int left_len = n - split;
    int i = 0;
    while (i < left_len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(left_len - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + split + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out + i), v, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < split) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(split - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out + left_len + i), v, vl);
        i += (int)vl;
    }
}

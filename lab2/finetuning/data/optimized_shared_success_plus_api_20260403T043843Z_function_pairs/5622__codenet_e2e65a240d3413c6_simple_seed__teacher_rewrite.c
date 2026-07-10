/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5622
 * Dataset record id: teacher::codenet_e2e65a240d3413c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2e65a240d3413c6_simple_seed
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
void build_split_concat_pair(const char *restrict str, int n, int i, char *restrict out12, char *restrict out21) {
    int len = n < 0 ? 0 : n;
    int split = i < 0 ? 0 : (i > len ? len : i);
    for (int j = 0; j < len; ++j) {
        int src = j + split;
        out12[j] = str[j];
        out21[j] = str[src < len ? src : (src - len)];
    }
    out12[len] = '\0';
    out21[len] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_split_concat_pair(const char *restrict str, int n, int i, char *restrict out12, char *restrict out21)
{
    int len = n < 0 ? 0 : n;
    int split = i < 0 ? 0 : (i > len ? len : i);

    int pos = 0;
    while (pos < len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len - pos));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + pos), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out12 + pos), v, vl);
        pos += (int)vl;
    }

    int left_len = len - split;
    pos = 0;
    while (pos < left_len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(left_len - pos));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + split + pos), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out21 + pos), v, vl);
        pos += (int)vl;
    }

    pos = 0;
    while (pos < split) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(split - pos));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + pos), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out21 + left_len + pos), v, vl);
        pos += (int)vl;
    }

    out12[len] = '\0';
    out21[len] = '\0';
}

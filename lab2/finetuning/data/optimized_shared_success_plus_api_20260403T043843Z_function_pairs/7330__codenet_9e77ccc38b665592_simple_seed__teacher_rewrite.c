/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7330
 * Dataset record id: teacher::codenet_9e77ccc38b665592_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9e77ccc38b665592_simple_seed
 * split: test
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
char *fix(const char *restrict n, int keta, char *restrict out) {
    int len = 0;
    while (n[len] != '\0') {
        ++len;
    }

    int pad = (keta > len) ? (keta - len) : 0;
    int total = len + pad;

    for (int i = 0; i < total; ++i) {
        out[i] = (i < pad) ? '0' : n[i - pad];
    }
    out[total] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *fix(const char *restrict n, int keta, char *restrict out)
{
    int len = 0;
    while (n[len] != '\0') {
        ++len;
    }

    int pad = (keta > len) ? (keta - len) : 0;
    int total = len + pad;

    size_t i = 0;
    while (i < (size_t)pad) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)pad - i);
        vuint8m8_t v0 = __riscv_vmv_v_x_u8m8((uint8_t)'0', vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out + i), v0, vl);
        i += vl;
    }

    size_t j = 0;
    while (j < (size_t)len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)len - j);
        vuint8m8_t vn = __riscv_vle8_v_u8m8((const uint8_t *)(n + j), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out + (size_t)pad + j), vn, vl);
        j += vl;
    }

    out[total] = '\0';
    return out;
}

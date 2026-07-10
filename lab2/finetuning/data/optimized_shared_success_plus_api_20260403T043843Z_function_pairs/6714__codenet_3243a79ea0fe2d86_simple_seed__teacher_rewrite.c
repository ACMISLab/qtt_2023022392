/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6714
 * Dataset record id: teacher::codenet_3243a79ea0fe2d86_simple_seed::grounded_direct_v1
 * sample_id: codenet_3243a79ea0fe2d86_simple_seed
 * split: val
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
char *rev(const char *restrict str, char *restrict ret) {
    int l = 0;
    while (str[l] != '\0') {
        ++l;
    }
    for (int i = 0; i < l; ++i) {
        ret[i] = str[l - 1 - i];
    }
    ret[l] = '\0';
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *rev(const char *restrict str, char *restrict ret) {
    size_t l = 0;
    while (str[l] != '\0') {
        ++l;
    }

    size_t out = 0;
    const uint8_t *src = (const uint8_t *)(const void *)str;
    uint8_t *dst = (uint8_t *)(void *)ret;

    while (out < l) {
        size_t vl = __riscv_vsetvl_e8m1(l - out);
        const uint8_t *chunk = src + (l - out - vl);

        vuint8m1_t v = __riscv_vle8_v_u8m1(chunk, vl);
        vuint8m1_t idx = __riscv_vid_v_u8m1(vl);
        idx = __riscv_vrsub_vx_u8m1(idx, (uint8_t)(vl - 1), vl);
        v = __riscv_vrgather_vv_u8m1(v, idx, vl);
        __riscv_vse8_v_u8m1(dst + out, v, vl);

        out += vl;
    }

    ret[l] = '\0';
    return ret;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3786
 * Dataset record id: teacher::codenet_9180940dbf8b7ded_variant_a::grounded_direct_v1
 * sample_id: codenet_9180940dbf8b7ded_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
char *to_lower_ascii_inplace(char *str)
{
    if (str == 0) {
        return str;
    }
    for (int i = 0; str[i] != '\0'; ++i) {
        unsigned char ch = (unsigned char)str[i];
        if (ch >= 'A' && ch <= 'Z') {
            str[i] = (char)(ch + 32);
        }
    }
    return str;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *to_lower_ascii_inplace(char *str)
{
    if (str == 0) {
        return str;
    }

    unsigned char *p = (unsigned char *)str;
    size_t len = 0;
    while (p[len] != '\0') {
        ++len;
    }

    for (size_t i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e8m8(len - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p + i, vl);

        vuint8m8_t t = __riscv_vsub_vx_u8m8(v, (uint8_t)'A', vl);
        vbool1_t m = __riscv_vmsleu_vx_u8m8_b1(t, (uint8_t)('Z' - 'A'), vl);
        vuint8m8_t vplus = __riscv_vadd_vx_u8m8(v, (uint8_t)32, vl);
        v = __riscv_vmerge_vvm_u8m8(v, vplus, m, vl);

        __riscv_vse8_v_u8m8(p + i, v, vl);
        i += vl;
    }

    return str;
}

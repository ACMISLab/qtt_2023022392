/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0725
 * Dataset record id: teacher::codenet_0bdc5f42b2c0efac_simple_seed::grounded_direct_v1
 * sample_id: codenet_0bdc5f42b2c0efac_simple_seed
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
int left_pad_zero(const char *src, int l, char *dst) {
    int len = 0;
    for (int i = 0; src[i] != '\0'; ++i) {
        ++len;
    }
    int pad = l > len ? l - len : 0;
    int out_len = len + pad;
    for (int i = 0; i < out_len; ++i) {
        int j = i - pad;
        dst[i] = j >= 0 ? src[j] : '0';
    }
    dst[out_len] = '\0';
    return out_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int left_pad_zero(const char *src, int l, char *dst)
{
    int len = 0;
    while (src[len] != '\0') {
        ++len;
    }

    const int pad = (l > len) ? (l - len) : 0;
    const int out_len = len + pad;

    for (int i = 0; i < pad;) {
        const size_t vl = __riscv_vsetvl_e8m8((size_t)(pad - i));
        const vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)'0', vl);
        __riscv_vse8_v_u8m8((uint8_t *)dst + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < len;) {
        const size_t vl = __riscv_vsetvl_e8m8((size_t)(len - i));
        const vuint8m8_t vs = __riscv_vle8_v_u8m8((const uint8_t *)src + i, vl);
        __riscv_vse8_v_u8m8((uint8_t *)dst + pad + i, vs, vl);
        i += (int)vl;
    }

    dst[out_len] = '\0';
    return out_len;
}

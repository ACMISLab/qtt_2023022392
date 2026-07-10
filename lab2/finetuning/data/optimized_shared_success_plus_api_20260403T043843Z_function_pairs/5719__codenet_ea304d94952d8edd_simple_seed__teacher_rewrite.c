/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5719
 * Dataset record id: teacher::codenet_ea304d94952d8edd_simple_seed::grounded_direct_v1
 * sample_id: codenet_ea304d94952d8edd_simple_seed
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
void fill_zero(char *restrict s, int L) {
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }
    if (len < L) {
        int pad = L - len;
        for (int i = len; i >= 0; --i) {
            s[i + pad] = s[i];
        }
        for (int i = 0; i < pad; ++i) {
            s[i] = '0';
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_zero(char *restrict s, int L)
{
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }

    if (len < L) {
        size_t pad = (size_t)(L - len);

        size_t n = (size_t)len + 1u;
        size_t i = n;
        while (i > 0u) {
            size_t vl = __riscv_vsetvl_e8m8(i);
            i -= vl;

            vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(s + i), vl);
            __riscv_vse8_v_u8m8((uint8_t *)(s + pad + i), v, vl);
        }

        size_t off = 0u;
        while (off < pad) {
            size_t vl = __riscv_vsetvl_e8m8(pad - off);

            vuint8m8_t v0 = __riscv_vmv_v_x_u8m8((uint8_t)'0', vl);
            __riscv_vse8_v_u8m8((uint8_t *)(s + off), v0, vl);

            off += vl;
        }
    }
}

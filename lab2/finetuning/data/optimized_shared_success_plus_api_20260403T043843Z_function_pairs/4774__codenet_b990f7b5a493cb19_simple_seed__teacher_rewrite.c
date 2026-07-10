/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4774
 * Dataset record id: teacher::codenet_b990f7b5a493cb19_simple_seed::grounded_direct_v1
 * sample_id: codenet_b990f7b5a493cb19_simple_seed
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
int format_uint_zero_pad(unsigned int a, int l, char *out) {
    int digits = 1;
    unsigned int t = a;
    while (t >= 10u) {
        t /= 10u;
        ++digits;
    }
    int len = digits > l ? digits : l;
    int i = len - 1;
    while (i >= 0) {
        out[i] = (char)('0' + (a % 10u));
        a /= 10u;
        --i;
    }
    out[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int format_uint_zero_pad(unsigned int a, int l, char *out)
{
    int digits = 1;
    unsigned int t = a;
    while (t >= 10u) {
        t /= 10u;
        ++digits;
    }

    int len = (digits > l) ? digits : l;

    // Fill with numeric 0 digits (not ASCII), then add '0' across the whole
    // output with a vector add.
    int pos = 0;
    while (pos < len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - pos));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(out + pos), vz, vl);
        pos += (int)vl;
    }

    unsigned int x = a;
    for (int k = 0; k < digits; ++k) {
        out[len - 1 - k] = (char)(x % 10u);
        x /= 10u;
    }

    pos = 0;
    while (pos < len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - pos));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(out + pos), vl);
        v = __riscv_vadd_vx_u8m1(v, (uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((uint8_t *)(out + pos), v, vl);
        pos += (int)vl;
    }

    out[len] = '\0';
    return len;
}

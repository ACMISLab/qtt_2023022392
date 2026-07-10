/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2219
 * Dataset record id: teacher::codenet_508388d0bfd52960_variant_a::grounded_direct_v1
 * sample_id: codenet_508388d0bfd52960_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
long parse_and_scale_digits(const char *s, int len, int zeros) {
    long value = 0;
    for (int i = 0; i < len; ++i) {
        char ch = s[i];
        if (ch >= '0' && ch <= '9') {
            value = value * 10 + (long)(ch - '0');
        }
    }
    for (int i = 0; i < zeros; ++i) {
        value = value * 10;
    }
    return value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long parse_and_scale_digits(const char *s, int len, int zeros)
{
    if (len <= 0) {
        long value = 0;
        for (int i = 0; i < zeros; ++i) {
            value = value * 10;
        }
        return value;
    }

    int64_t digits[len];
    int dcount = 0;
    for (int i = 0; i < len; ++i) {
        unsigned char ch = (unsigned char)s[i];
        if (ch - (unsigned char)'0' <= 9u) {
            digits[dcount++] = (int64_t)(ch - (unsigned char)'0');
        }
    }

    for (int i = 0, j = dcount - 1; i < j; ++i, --j) {
        int64_t t = digits[i];
        digits[i] = digits[j];
        digits[j] = t;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);

    int64_t pow10_table[vlmax];
    pow10_table[0] = 1;
    for (size_t i = 1; i < vlmax; ++i) {
        pow10_table[i] = pow10_table[i - 1] * 10;
    }

    vint64m1_t vpow10 = __riscv_vle64_v_i64m1((const int64_t *)pow10_table, vlmax);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int processed = 0;
    int64_t pow_base = 1;
    while (processed < dcount) {
        int remaining = dcount - processed;
        size_t chunk = remaining < (int)vlmax ? (size_t)remaining : vlmax;
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, chunk, vlmax);

        vint64m1_t vdig =
            __riscv_vlse64_v_i64m1_m(m, (const int64_t *)(digits + processed), (ptrdiff_t)sizeof(int64_t), vlmax);
        vint64m1_t vp = __riscv_vmul_vx_i64m1(vpow10, pow_base, vlmax);
        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vdig, vp, vlmax);
        vacc = __riscv_vadd_vv_i64m1_m(m, vacc, vprod, vlmax);

        processed += (int)chunk;
        for (size_t i = 0; i < chunk; ++i) {
            pow_base *= 10;
        }
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    long value = (long)__riscv_vmv_x_s_i64m1_i64(vsum);
    for (int i = 0; i < zeros; ++i) {
        value = value * 10;
    }
    return value;
}

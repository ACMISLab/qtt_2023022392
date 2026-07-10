/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5811
 * Dataset record id: teacher::codenet_f2c27d2324740e24_variant_a::grounded_direct_v1
 * sample_id: codenet_f2c27d2324740e24_variant_a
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
int count_base_digits_with_bins(int n, int base, int *bins, int bins_len)
{
    if (base <= 1 || bins == 0 || bins_len <= 0) {
        return 0;
    }

    unsigned int x;
    if (n < 0) {
        x = (unsigned int)(-(n + 1)) + 1u;
    } else {
        x = (unsigned int)n;
    }

    if (x == 0u) {
        *(bins + 0) = *(bins + 0) + 1;
        return 1;
    }

    int count = 0;
    while (x != 0u) {
        int digit = (int)(x % (unsigned int)base);
        if (digit >= 0 && digit < bins_len) {
            *(bins + digit) = *(bins + digit) + 1;
        }
        count++;
        x /= (unsigned int)base;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_base_digits_with_bins(int n, int base, int *bins, int bins_len)
{
    if (base <= 1 || bins == 0 || bins_len <= 0) {
        return 0;
    }

    unsigned int x;
    if (n < 0) {
        x = (unsigned int)(-(n + 1)) + 1u;
    } else {
        x = (unsigned int)n;
    }

    int local_hist[bins_len];
    int32_t *lh = (int32_t *)local_hist;

    for (int i = 0; i < bins_len; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(bins_len - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(lh + i, vz, vl);
        i += (int)vl;
    }

    int count = 0;
    if (x == 0u) {
        local_hist[0] = local_hist[0] + 1;
        count = 1;
    } else {
        unsigned int baseu = (unsigned int)base;
        while (x != 0u) {
            int digit = (int)(x % baseu);
            if ((unsigned int)digit < (unsigned int)bins_len) {
                local_hist[digit] = local_hist[digit] + 1;
            }
            count++;
            x /= baseu;
        }
    }

    int32_t *b32 = (int32_t *)bins;
    for (int i = 0; i < bins_len; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(bins_len - i));
        vint32m8_t vb = __riscv_vle32_v_i32m8(b32 + i, vl);
        vint32m8_t vh = __riscv_vle32_v_i32m8(lh + i, vl);
        vint32m8_t vout = __riscv_vadd_vv_i32m8(vb, vh, vl);
        __riscv_vse32_v_i32m8(b32 + i, vout, vl);
        i += (int)vl;
    }

    return count;
}

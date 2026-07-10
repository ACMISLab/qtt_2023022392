/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7241
 * Dataset record id: teacher::codenet_12e497ec367bcf3b_simple_seed::grounded_direct_v1
 * sample_id: codenet_12e497ec367bcf3b_simple_seed
 * split: test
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
int format_ixcm(int x, char *out) {
    const char *symbol = "ixcm";
    int place = 1;
    int top = x;
    int j = 0;
    int k = 0;
    for (; top >= 10 && j < 3; ++j) {
        top /= 10;
        place *= 10;
    }
    for (; place > 0 && j >= 0; place /= 10, --j) {
        int d = x / place;
        if (d != 0) {
            if (d != 1) {
                out[k++] = (char)('0' + d);
            }
            out[k++] = symbol[j];
        }
        x %= place;
    }
    out[k] = '\0';
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int format_ixcm(int x, char *out)
{
    const char *symbol = "ixcm";
    int place = 1;
    int top = x;
    int j = 0;
    int k = 0;

    for (; top >= 10 && j < 3; ++j) {
        top /= 10;
        place *= 10;
    }

    int32_t digits[4] = {0, 0, 0, 0};
    int32_t ascii_digits[4] = {0, 0, 0, 0};

    {
        int rem = x;
        int p = place;
        for (int idx = j; idx >= 0; --idx) {
            int d = rem / p;
            digits[idx] = (int32_t)d;
            rem %= p;
            p /= 10;
        }
    }

    {
        int n = j + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vd = __riscv_vle32_v_i32m1(digits, vl);
        vd = __riscv_vadd_vx_i32m1(vd, (int32_t)'0', vl);
        __riscv_vse32_v_i32m1(ascii_digits, vd, vl);
    }

    for (int idx = j; idx >= 0; --idx) {
        int d = (int)digits[idx];
        if (d != 0) {
            if (d != 1) {
                out[k++] = (char)ascii_digits[idx];
            }
            out[k++] = symbol[idx];
        }
    }

    out[k] = '\0';
    return k;
}

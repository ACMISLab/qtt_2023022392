/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0305
 * Dataset record id: teacher::codenet_011467012f79208a_variant_a::grounded_direct_v1
 * sample_id: codenet_011467012f79208a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long accumulate_strided_base_digits(const char *buf, int n, int base, int stride, int threshold, int *kept_count)
{
    long long total = 0;
    long long place = 1;
    int kept = 0;
    int eff_base = (base > 1) ? base : 2;
    int step = (stride > 0) ? stride : 1;

    for (int i = n - 1; i >= 0; i -= step) {
        int d = (int)(unsigned char)buf[i] - '0';
        if (d < 0 || d >= eff_base) {
            continue;
        }
        if (d >= threshold) {
            total += (long long)d * place;
            kept++;
        }
        if (place <= 0x7fffffffffffffffLL / eff_base) {
            place *= eff_base;
        }
    }

    if (kept_count) {
        *kept_count = kept;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_strided_base_digits(const char *buf, int n, int base, int stride, int threshold, int *kept_count)
{
    long long total = 0;
    long long place = 1;
    int kept = 0;
    int eff_base = (base > 1) ? base : 2;
    int step = (stride > 0) ? stride : 1;
    long long place_limit = 0x7fffffffffffffffLL / (long long)eff_base;
    int i = n - 1;

    while (i >= 0) {
        size_t remaining = (size_t)(i / step + 1);
        size_t request = remaining < 256 ? remaining : 256;
        size_t vl = __riscv_vsetvl_e64m1(request);

        int64_t kept_buf[256];
        int64_t digit_buf[256];
        int64_t place_buf[256];

        for (size_t lane = 0; lane < vl; ++lane, i -= step) {
            int d = (int)(unsigned char)buf[i] - '0';
            int64_t digit = 0;
            int64_t keep = 0;
            int64_t p = 0;

            if (d >= 0 && d < eff_base) {
                if (d >= threshold) {
                    digit = (int64_t)d;
                    p = (int64_t)place;
                    keep = 1;
                }
                if (place <= place_limit) {
                    place *= (long long)eff_base;
                }
            }

            digit_buf[lane] = digit;
            place_buf[lane] = p;
            kept_buf[lane] = keep;
        }

        vint64m1_t vdigits = __riscv_vle64_v_i64m1(digit_buf, vl);
        vint64m1_t vplaces = __riscv_vle64_v_i64m1(place_buf, vl);
        vint64m1_t vcontrib = __riscv_vmul_vv_i64m1(vdigits, vplaces, vl);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vcontrib_sum = __riscv_vredsum_vs_i64m1_i64m1(vcontrib, vzero, vl);
        int64_t contrib_sum_arr[1];
        __riscv_vse64_v_i64m1(contrib_sum_arr, vcontrib_sum, 1);
        total += (long long)contrib_sum_arr[0];

        vint64m1_t vkept = __riscv_vle64_v_i64m1(kept_buf, vl);
        vint64m1_t vkept_sum = __riscv_vredsum_vs_i64m1_i64m1(vkept, vzero, vl);
        int64_t kept_sum_arr[1];
        __riscv_vse64_v_i64m1(kept_sum_arr, vkept_sum, 1);
        kept += (int)kept_sum_arr[0];
    }

    if (kept_count) {
        *kept_count = kept;
    }
    return total;
}

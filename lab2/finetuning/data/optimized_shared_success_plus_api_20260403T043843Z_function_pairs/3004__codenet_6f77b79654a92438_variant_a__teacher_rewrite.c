/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3004
 * Dataset record id: teacher::codenet_6f77b79654a92438_variant_a::grounded_direct_v1
 * sample_id: codenet_6f77b79654a92438_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long parity_strided_fold(const int *input, int n, int bias, int *output) {
    if (input == 0 || output == 0 || n <= 0) {
        return 0;
    }

    long long acc = (long long)bias;
    int positive_count = 0;
    int negative_count = 0;

    for (int i = n - 1;; i -= 2) {
        int v = *(input + i);

        if (v >= 0) {
            acc += (long long)v;
            positive_count++;
        } else {
            acc += (long long)(v / 2);
            negative_count++;
        }

        if ((acc & 1LL) == 0) {
            output[i] = (int)(acc / 2);
        } else {
            output[i] = (int)acc;
        }

        if (i == 0 || i == 1) {
            break;
        }
    }

    for (int i = n - 2; i >= 0; i -= 2) {
        long long diff = acc - (long long)input[i];
        if (diff < 0) {
            diff = -diff;
        }
        if (diff > 2147483647LL) {
            output[i] = 2147483647;
        } else {
            output[i] = (int)diff;
        }
    }

    return acc + (long long)(positive_count - negative_count);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long parity_strided_fold(const int *input, int n, int bias, int *output)
{
    if (input == 0 || output == 0 || n <= 0) {
        return 0;
    }

    long long acc = (long long)bias;
    int positive_count = 0;
    int negative_count = 0;

    for (int i = n - 1;; i -= 2) {
        int v = input[i];

        if (v >= 0) {
            acc += (long long)v;
            positive_count++;
        } else {
            acc += (long long)(v / 2);
            negative_count++;
        }

        if ((acc & 1LL) == 0) {
            output[i] = (int)(acc / 2);
        } else {
            output[i] = (int)acc;
        }

        if (i == 0 || i == 1) {
            break;
        }
    }

    int second_count = n / 2;
    if (second_count > 0) {
        ptrdiff_t stride_bytes = -(ptrdiff_t)(2 * (ptrdiff_t)sizeof(int));
        int processed = 0;
        while (processed < second_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(second_count - processed));
            int base_idx = (n - 2) - (processed << 1);
            const int *pin = input + base_idx;
            int *pout = output + base_idx;

            vint32m1_t vx = __riscv_vlse32_v_i32m1(pin, stride_bytes, vl);
            vint64m2_t vin = __riscv_vsext_vf2_i64m2(vx, vl);
            vint64m2_t vdiff = __riscv_vadd_vx_i64m2(vin, -(long long)acc, vl);

            vint64m2_t sign = __riscv_vsra_vx_i64m2(vdiff, 63, vl);
            vint64m2_t vabs =
                __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vdiff, sign, vl), sign, vl);

            vint32m1_t vout = __riscv_vnclip_wx_i32m1(vabs, 0, 0, vl);
            __riscv_vsse32_v_i32m1(pout, stride_bytes, vout, vl);

            processed += (int)vl;
        }
    }

    return acc + (long long)(positive_count - negative_count);
}

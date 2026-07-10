/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4507
 * Dataset record id: teacher::codenet_ae299346c65f7a34_variant_a::grounded_direct_v1
 * sample_id: codenet_ae299346c65f7a34_variant_a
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
int parse_strided_signed_reduce(const char *src, int n, int stride, int *bins, int bin_count) {
    int i = 0;
    int produced = 0;

    if (!src || !bins || n <= 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < bin_count) {
        bins[i] = 0;
        i++;
    }

    i = 0;
    while (i < n) {
        int neg = 0;
        int value = 0;
        int has_digit = 0;
        char ch = src[i];

        while (i < n && ch != '-' && (ch < '0' || ch > '9')) {
            i += stride;
            if (i < n) {
                ch = src[i];
            }
        }
        if (i >= n) {
            break;
        }

        if (src[i] == '-') {
            neg = 1;
            i += stride;
        }

        while (i < n) {
            ch = src[i];
            if (ch < '0' || ch > '9') {
                break;
            }
            value = (value << 3) + (value << 1) + (ch - '0');
            has_digit = 1;
            i += stride;
        }

        if (!has_digit) {
            continue;
        }
        if (neg) {
            value = -value;
        }

        {
            int idx = produced % bin_count;
            if (value >= 0) {
                bins[idx] += value;
            } else if (value < bins[idx]) {
                bins[idx] = value;
            }
        }
        produced++;

        if (i < n) {
            i += stride;
        }
    }

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_strided_signed_reduce(const char *src, int n, int stride, int *bins, int bin_count)
{
    int i = 0;
    int produced = 0;

    if (!src || !bins || n <= 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    {
        int j = 0;
        while (j < bin_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(bins + j), vz, vl);
            j += (int)vl;
        }
    }

    i = 0;
    while (i < n) {
        int neg = 0;
        int value = 0;
        int has_digit = 0;
        char ch = src[i];

        while (i < n && ch != '-' && (ch < '0' || ch > '9')) {
            i += stride;
            if (i < n) {
                ch = src[i];
            }
        }
        if (i >= n) {
            break;
        }

        if (src[i] == '-') {
            neg = 1;
            i += stride;
        }

        while (i < n) {
            ch = src[i];
            if (ch < '0' || ch > '9') {
                break;
            }
            value = (value << 3) + (value << 1) + (ch - '0');
            has_digit = 1;
            i += stride;
        }

        if (!has_digit) {
            continue;
        }

        if (neg) {
            value = -value;
        }

        {
            int idx = produced % bin_count;
            if (value >= 0) {
                bins[idx] += value;
            } else if (value < bins[idx]) {
                bins[idx] = value;
            }
        }
        produced++;

        if (i < n) {
            i += stride;
        }
    }

    return produced;
}

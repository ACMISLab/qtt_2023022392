/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4745
 * Dataset record id: teacher::codenet_b8b678f9c723ab5d_variant_a::grounded_direct_v1
 * sample_id: codenet_b8b678f9c723ab5d_variant_a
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
int stride_digit_bins_reduce(const char *src, int len, int stride, int *bins, int bin_count)
{
    int i = 0;
    int token = 0;
    int total = 0;

    if (src == 0 || bins == 0 || len <= 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < len) {
        while (i < len) {
            char c = src[i];
            if (c >= '0' && c <= '9') {
                break;
            }
            i += stride;
        }
        if (i >= len) {
            break;
        }

        {
            int value = 0;
            int digits = 0;

            while (i < len) {
                char c = src[i];
                if (c < '0' || c > '9') {
                    break;
                }
                value = (value << 3) + (value << 1) + (c - '0');
                digits++;
                i += stride;
            }

            if (digits > 0) {
                int idx = (value + token) % bin_count;
                if ((token & 1) == 0) {
                    bins[idx] += value;
                } else if (value > bins[idx]) {
                    bins[idx] = value;
                } else {
                    bins[idx] -= value / (digits + 1);
                }
                token++;
            }
        }
    }

    i = 0;
    while (i < bin_count) {
        total += bins[i];
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_digit_bins_reduce(const char *src, int len, int stride, int *bins, int bin_count)
{
    int i = 0;
    int token = 0;

    if (src == 0 || bins == 0 || len <= 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < len) {
        while (i < len) {
            char c = src[i];
            if (c >= '0' && c <= '9') {
                break;
            }
            i += stride;
        }
        if (i >= len) {
            break;
        }

        {
            int value = 0;
            int digits = 0;

            while (i < len) {
                char c = src[i];
                if (c < '0' || c > '9') {
                    break;
                }
                value = (value << 3) + (value << 1) + (c - '0');
                digits++;
                i += stride;
            }

            if (digits > 0) {
                int idx = (value + token) % bin_count;
                if ((token & 1) == 0) {
                    bins[idx] += value;
                } else if (value > bins[idx]) {
                    bins[idx] = value;
                } else {
                    bins[idx] -= value / (digits + 1);
                }
                token++;
            }
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)bin_count);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int base = 0; base < bin_count; base += (int)vlmax) {
        const size_t remaining = (size_t)bin_count - (size_t)base;
        const vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)remaining, vlmax);
        const vint32m1_t vb = __riscv_vle32_v_i32m1_m(mvalid, (const int32_t *)(bins + base), vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(mvalid, vsum, vb, vlmax);
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vlmax);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vred, 1);
    return (int)out;
}

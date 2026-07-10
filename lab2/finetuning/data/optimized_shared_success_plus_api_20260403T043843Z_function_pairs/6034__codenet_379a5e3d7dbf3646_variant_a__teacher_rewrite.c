/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6034
 * Dataset record id: teacher::codenet_379a5e3d7dbf3646_variant_a::whitelist_strict_v1
 * sample_id: codenet_379a5e3d7dbf3646_variant_a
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
int build_strided_numbers(const char *src, int n, int stride, long long *out, int out_cap)
{
    int count = 0;
    long long current = -1;

    if (!src || !out || n <= 0 || out_cap <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride) {
        char c = *(src + i);

        if (c >= '0' && c <= '9') {
            int digit = c - '0';
            if (current < 0) {
                current = 0;
            }
            current = current * 10 + digit;
            if (current > 999999999999LL) {
                current -= digit;
            }
        } else if (current >= 0) {
            out[count] = current;
            count++;
            current = -1;
            if (count >= out_cap) {
                break;
            }
        }
    }

    if (current >= 0 && count < out_cap) {
        out[count] = current;
        count++;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_numbers(const char *src, int n, int stride, long long *out, int out_cap)
{
    int count = 0;
    long long current = -1;

    if (!src || !out || n <= 0 || out_cap <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    while (i < n && count < out_cap) {
        if (current < 0) {
            int rem = (int)(((long long)n - (long long)i + (long long)stride - 1LL) / (long long)stride);
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                vuint8m1_t vc = __riscv_vlse8_v_u8m1((const uint8_t *)(src + i), (ptrdiff_t)stride, vl);
                vuint8m1_t d = __riscv_vsub_vx_u8m1(vc, (uint8_t)'0', vl);
                vbool8_t is_digit = __riscv_vmsltu_vx_u8m1_b8(d, (uint8_t)10, vl);
                long first = __riscv_vfirst_m_b8(is_digit, vl);
                if (first < 0) {
                    i += (int)vl * stride;
                    rem -= (int)vl;
                } else {
                    i += (int)first * stride;
                    break;
                }
            }
            if (i >= n) {
                break;
            }
        }

        int pos = i;
        int rem = (int)(((long long)n - (long long)pos + (long long)stride - 1LL) / (long long)stride);
        int run_len = 0;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
            vuint8m1_t vc = __riscv_vlse8_v_u8m1((const uint8_t *)(src + pos), (ptrdiff_t)stride, vl);
            vuint8m1_t d = __riscv_vsub_vx_u8m1(vc, (uint8_t)'0', vl);
            vbool8_t is_digit = __riscv_vmsltu_vx_u8m1_b8(d, (uint8_t)10, vl);
            vbool8_t not_digit = __riscv_vmnot_m_b8(is_digit, vl);
            long first = __riscv_vfirst_m_b8(not_digit, vl);
            if (first < 0) {
                run_len += (int)vl;
                pos += (int)vl * stride;
                rem -= (int)vl;
            } else {
                run_len += (int)first;
                pos += (int)first * stride;
                break;
            }
        }

        if (run_len <= 0) {
            i += stride;
            continue;
        }

        if (current < 0) {
            current = 0;
        }

        int consumed = 0;
        while (consumed < run_len && current < 100000000000LL) {
            int digit = (int)(*(src + i + consumed * stride) - '0');
            current = current * 10 + (long long)digit;
            if (current > 999999999999LL) {
                current -= (long long)digit;
            }
            consumed++;
        }
        for (; consumed < run_len; ++consumed) {
            current *= 10LL;
        }

        i = pos;
        if (i < n) {
            out[count++] = current;
            current = -1;
            i += stride;
        }
    }

    if (current >= 0 && count < out_cap) {
        out[count] = current;
        count++;
    }

    return count;
}

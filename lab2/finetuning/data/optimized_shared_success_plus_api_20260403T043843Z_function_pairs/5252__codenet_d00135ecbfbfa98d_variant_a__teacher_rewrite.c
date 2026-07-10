/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5252
 * Dataset record id: teacher::codenet_d00135ecbfbfa98d_variant_a::grounded_direct_v1
 * sample_id: codenet_d00135ecbfbfa98d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int extract_strided_numbers(const char *buf, int len, int stride, int *out, int out_len, int limit) {
    int i = 0;
    int k = 0;
    int total = 0;

    if (stride < 1) stride = 1;
    if (limit <= 0) limit = 2147483647;

    while (i < len && k < out_len) {
        while (i < len && (buf[i] < '0' || buf[i] > '9')) {
            i += stride;
        }
        if (i >= len) break;

        int value = 0;
        while (i < len && buf[i] >= '0' && buf[i] <= '9') {
            int digit = buf[i] - '0';
            if (value > (limit - digit) / 10) {
                value = limit;
            } else {
                value = value * 10 + digit;
            }
            i += stride;
        }

        if ((k & 1) == 0) {
            out[k] = value;
        } else {
            out[k] = (value > out[k - 1]) ? value : out[k - 1];
        }

        if (out[k] >= limit / 2) {
            total += out[k];
        } else {
            total -= out[k];
        }
        k++;
    }

    while (k < out_len) {
        out[k] = 0;
        k++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_strided_numbers(const char *buf, int len, int stride, int *out, int out_len, int limit)
{
    int p = 0;
    int k = 0;
    int total = 0;

    if (stride < 1) {
        stride = 1;
    }
    if (limit <= 0) {
        limit = 2147483647;
    }

    int sample_count = 0;
    if (len > 0) {
        sample_count = len / stride;
        if (len % stride != 0) {
            sample_count += 1;
        }
    }

    const unsigned char *base = (const unsigned char *)buf;
    ptrdiff_t byte_stride = (ptrdiff_t)stride;

    while (p < sample_count && k < out_len) {
        while (p < sample_count) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(sample_count - p));
            const unsigned char *ptr = base + (size_t)p * (size_t)stride;
            vuint8m1_t vch = __riscv_vlse8_v_u8m1(ptr, byte_stride, vl);
            vuint8m1_t vsub = __riscv_vsub_vx_u8m1(vch, (unsigned char)'0', vl);
            vbool8_t m_digit = __riscv_vmsltu_vx_u8m1_b8(vsub, (unsigned char)10, vl);

            long first = __riscv_vfirst_m_b8(m_digit, vl);
            if (first >= 0) {
                p += (int)first;
                break;
            }
            p += (int)vl;
        }

        if (p >= sample_count) {
            break;
        }

        int value = 0;
        while (p < sample_count) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(sample_count - p));
            const unsigned char *ptr = base + (size_t)p * (size_t)stride;
            vuint8m1_t vch = __riscv_vlse8_v_u8m1(ptr, byte_stride, vl);
            vuint8m1_t vsub = __riscv_vsub_vx_u8m1(vch, (unsigned char)'0', vl);
            vbool8_t m_digit = __riscv_vmsltu_vx_u8m1_b8(vsub, (unsigned char)10, vl);
            vbool8_t m_not_digit = __riscv_vmnot_m_b8(m_digit, vl);
            long first_not = __riscv_vfirst_m_b8(m_not_digit, vl);
            size_t run = (first_not < 0) ? vl : (size_t)first_not;

            for (size_t j = 0; j < run; ++j) {
                int digit = (int)(base[(size_t)(p + (int)j) * (size_t)stride] - (unsigned char)'0');
                if (value > (limit - digit) / 10) {
                    value = limit;
                } else {
                    value = value * 10 + digit;
                }
            }

            p += (int)run;
            if (run < vl) {
                break;
            }
        }

        if ((k & 1) == 0) {
            out[k] = value;
        } else {
            out[k] = (value > out[k - 1]) ? value : out[k - 1];
        }

        if (out[k] >= limit / 2) {
            total += out[k];
        } else {
            total -= out[k];
        }
        k += 1;
    }

    while (k < out_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(out_len - k));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(out + k, vzero, vl);
        k += (int)vl;
    }

    return total;
}

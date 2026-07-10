/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1870
 * Dataset record id: teacher::codenet_42e6bc9c1dc6ac11_variant_a::grounded_direct_v1
 * sample_id: codenet_42e6bc9c1dc6ac11_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int scatter_parse_reduce(const char *str, int len, int stride, int *acc, int acc_len)
{
    int i = 0;
    int token = 0;
    int reduced = 0;

    if (str == 0 || acc == 0 || len <= 0 || stride <= 0 || acc_len <= 0) {
        return 0;
    }

    while (i < len && str[i] != '\0') {
        int sign = 1;
        int value = 0;

        while (i < len && str[i] != '\0' &&
               !(str[i] == '-' || (str[i] >= '0' && str[i] <= '9'))) {
            i++;
        }
        if (i >= len || str[i] == '\0') {
            break;
        }

        if (str[i] == '-') {
            sign = -1;
            i++;
        }

        if (i >= len || str[i] < '0' || str[i] > '9') {
            continue;
        }

        while (i < len && str[i] != '\0' && str[i] >= '0' && str[i] <= '9') {
            int digit = str[i] - '0';
            if (value > 214748364 || (value == 214748364 && digit > 7)) {
                value = 2147483647;
                while (i < len && str[i] != '\0' && str[i] >= '0' && str[i] <= '9') {
                    i++;
                }
                break;
            }
            value = value * 10 + digit;
            i++;
        }

        {
            int idx = (token * stride) % acc_len;
            int delta = (sign > 0) ? value : -value;
            int cur = acc[idx];

            if (delta >= 0) {
                if (delta > cur) {
                    acc[idx] = cur + (delta - cur + 1) / 2;
                } else {
                    acc[idx] = cur - (cur - delta) / 4;
                }
            } else {
                int neg = -delta;
                if (cur > neg) {
                    acc[idx] = cur - neg;
                } else {
                    acc[idx] = cur + delta / 2;
                }
            }
        }

        token++;
    }

    i = 0;
    while (i < acc_len) {
        int x = acc[i];
        if (x > 0 && reduced > 2147483647 - x) {
            reduced = 2147483647;
        } else if (x < 0 && reduced < (-2147483647 - 1) - x) {
            reduced = -2147483647 - 1;
        } else {
            reduced += x;
        }
        i += stride;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scatter_parse_reduce(const char *str, int len, int stride, int *acc,
                         int acc_len)
{
    int i = 0;
    int token = 0;
    int reduced = 0;

    if (str == 0 || acc == 0 || len <= 0 || stride <= 0 || acc_len <= 0) {
        return 0;
    }

    while (i < len && str[i] != '\0') {
        int sign = 1;
        int value = 0;

        while (i < len) {
            size_t remaining = (size_t)(len - i);
            if (remaining == 0) {
                break;
            }

            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t v =
                __riscv_vle8_v_u8m1((const uint8_t *)(str + i), vl);

            vbool8_t mz = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
            vbool8_t mdash =
                __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'-', vl);
            vbool8_t mge0 =
                __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'0', vl);
            vbool8_t mle9 = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'9', vl);
            vbool8_t mdigit = __riscv_vmand_mm_b8(mge0, mle9, vl);
            vbool8_t mtmp = __riscv_vmor_mm_b8(mdash, mdigit, vl);
            vbool8_t mspecial = __riscv_vmor_mm_b8(mz, mtmp, vl);

            long pos = __riscv_vfirst_m_b8(mspecial, vl);
            if (pos < 0) {
                i += (int)vl;
                continue;
            }
            i += (int)pos;
            break;
        }

        if (i >= len || str[i] == '\0') {
            break;
        }

        if (str[i] == '-') {
            sign = -1;
            i++;
        }

        if (i >= len || str[i] < '0' || str[i] > '9') {
            continue;
        }

        while (i < len && str[i] != '\0' && str[i] >= '0' && str[i] <= '9') {
            int digit = str[i] - '0';
            if (value > 214748364 || (value == 214748364 && digit > 7)) {
                value = 2147483647;
                while (i < len && str[i] != '\0' && str[i] >= '0' &&
                       str[i] <= '9') {
                    i++;
                }
                break;
            }
            value = value * 10 + digit;
            i++;
        }

        {
            int idx = (token * stride) % acc_len;
            int delta = (sign > 0) ? value : -value;
            int cur = acc[idx];

            if (delta >= 0) {
                if (delta > cur) {
                    acc[idx] = cur + (delta - cur + 1) / 2;
                } else {
                    acc[idx] = cur - (cur - delta) / 4;
                }
            } else {
                int neg = -delta;
                if (cur > neg) {
                    acc[idx] = cur - neg;
                } else {
                    acc[idx] = cur + delta / 2;
                }
            }
        }

        token++;
    }

    i = 0;
    while (i < acc_len) {
        int x = acc[i];
        if (x > 0 && reduced > 2147483647 - x) {
            reduced = 2147483647;
        } else if (x < 0 && reduced < (-2147483647 - 1) - x) {
            reduced = -2147483647 - 1;
        } else {
            reduced += x;
        }
        i += stride;
    }

    return reduced;
}

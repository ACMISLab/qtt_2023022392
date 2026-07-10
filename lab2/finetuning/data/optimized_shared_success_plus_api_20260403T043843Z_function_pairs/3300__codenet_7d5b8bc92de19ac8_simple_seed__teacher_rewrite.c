/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3300
 * Dataset record id: teacher::codenet_7d5b8bc92de19ac8_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d5b8bc92de19ac8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void fill_mcxi_digits(const char *mcxi, int mcxi_len, const char moji[2], const char *number, int number_len, int digit[2]) {
    digit[0] = 0;
    digit[1] = 0;

    for (int i = mcxi_len; i > 1; --i) {
        if (mcxi[i - 1] == moji[0]) {
            digit[0] = 1;
            for (int j = 0; j < number_len; ++j) {
                if (mcxi[i - 2] == number[j]) {
                    digit[0] = j + 2;
                    --i;
                    break;
                }
            }
        } else if (mcxi[i - 1] == moji[1]) {
            digit[1] = 1;
            for (int j = 0; j < number_len; ++j) {
                if (mcxi[i - 2] == number[j]) {
                    digit[1] = j + 2;
                    --i;
                    break;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_mcxi_digits(const char *mcxi, int mcxi_len, const char moji[2], const char *number,
                      int number_len, int digit[2])
{
    digit[0] = 0;
    digit[1] = 0;

    for (int i = mcxi_len; i > 1; --i) {
        unsigned char cur = (unsigned char)mcxi[i - 1];
        int which = -1;
        if (cur == (unsigned char)moji[0]) {
            which = 0;
        } else if (cur == (unsigned char)moji[1]) {
            which = 1;
        } else {
            continue;
        }

        digit[which] = 1;

        if (number_len <= 0) {
            continue;
        }

        unsigned char prev = (unsigned char)mcxi[i - 2];
        const unsigned char *num = (const unsigned char *)number;
        size_t remaining = (size_t)number_len;
        size_t offset = 0;
        int found = -1;

        while (remaining != 0) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vnum = __riscv_vle8_v_u8m1(num + offset, vl);
            vbool8_t mmatch = __riscv_vmseq_vx_u8m1_b8(vnum, prev, vl);
            long idx = __riscv_vfirst_m_b8(mmatch, vl);
            if (idx >= 0) {
                found = (int)offset + (int)idx;
                break;
            }
            offset += vl;
            remaining -= vl;
        }

        if (found >= 0) {
            digit[which] = found + 2;
            --i;
        }
    }
}

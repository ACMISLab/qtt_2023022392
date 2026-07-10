/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5517
 * Dataset record id: teacher::codenet_db224eb4756a0325_simple_seed::grounded_direct_v1
 * sample_id: codenet_db224eb4756a0325_simple_seed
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
int accumulate_moji_sum(const char *in, int n, const char moji[4], const int kei[4]) {
    int sum = 0;
    int memo = 0;

    for (int i = 0; i < n; ++i) {
        if (in[i] >= '0' && in[i] <= '9') {
            memo = memo * 10 + (in[i] - '0');
        } else {
            for (int t = 0; t < 4; ++t) {
                if (moji[t] == in[i]) {
                    if (memo != 0) {
                        sum += kei[t] * memo;
                        memo = 0;
                    } else {
                        sum += kei[t];
                    }
                }
            }
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_moji_sum(const char *in, int n, const char moji[4], const int kei[4])
{
    int sum = 0;
    int memo = 0;

    const uint8_t mo0 = (uint8_t)(unsigned char)moji[0];
    const uint8_t mo1 = (uint8_t)(unsigned char)moji[1];
    const uint8_t mo2 = (uint8_t)(unsigned char)moji[2];
    const uint8_t mo3 = (uint8_t)(unsigned char)moji[3];

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        const uint8_t *ptr = (const uint8_t *)(in + i);
        vuint8m1_t vch = __riscv_vle8_v_u8m1(ptr, vl);

        vbool8_t md_lo = __riscv_vmsgeu_vx_u8m1_b8(vch, (uint8_t)'0', vl);
        vbool8_t md_hi = __riscv_vmsleu_vx_u8m1_b8(vch, (uint8_t)'9', vl);
        vbool8_t md = __riscv_vmand_mm_b8(md_lo, md_hi, vl);

        vbool8_t mm0 = __riscv_vmseq_vx_u8m1_b8(vch, mo0, vl);
        vbool8_t mm1 = __riscv_vmseq_vx_u8m1_b8(vch, mo1, vl);
        vbool8_t mm2 = __riscv_vmseq_vx_u8m1_b8(vch, mo2, vl);
        vbool8_t mm3 = __riscv_vmseq_vx_u8m1_b8(vch, mo3, vl);

        vbool8_t mint = __riscv_vmor_mm_b8(md, mm0, vl);
        mint = __riscv_vmor_mm_b8(mint, mm1, vl);
        mint = __riscv_vmor_mm_b8(mint, mm2, vl);
        mint = __riscv_vmor_mm_b8(mint, mm3, vl);

        if (__riscv_vcpop_m_b8(mint, vl) == 0) {
            i += (int)vl;
            continue;
        }

        for (size_t j = 0; j < vl; ++j) {
            unsigned char c = (unsigned char)in[i + (int)j];
            if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
                memo = memo * 10 + (int)(c - (unsigned char)'0');
            } else {
                if (c == (unsigned char)moji[0]) {
                    if (memo != 0) {
                        sum += kei[0] * memo;
                        memo = 0;
                    } else {
                        sum += kei[0];
                    }
                }
                if (c == (unsigned char)moji[1]) {
                    if (memo != 0) {
                        sum += kei[1] * memo;
                        memo = 0;
                    } else {
                        sum += kei[1];
                    }
                }
                if (c == (unsigned char)moji[2]) {
                    if (memo != 0) {
                        sum += kei[2] * memo;
                        memo = 0;
                    } else {
                        sum += kei[2];
                    }
                }
                if (c == (unsigned char)moji[3]) {
                    if (memo != 0) {
                        sum += kei[3] * memo;
                        memo = 0;
                    } else {
                        sum += kei[3];
                    }
                }
            }
        }

        i += (int)vl;
    }

    return sum;
}

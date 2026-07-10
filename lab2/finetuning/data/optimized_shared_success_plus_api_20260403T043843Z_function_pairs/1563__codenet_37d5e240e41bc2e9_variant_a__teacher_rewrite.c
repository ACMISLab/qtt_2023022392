/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1563
 * Dataset record id: teacher::codenet_37d5e240e41bc2e9_variant_a::grounded_direct_v1
 * sample_id: codenet_37d5e240e41bc2e9_variant_a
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
int update_histogram_from_pcm(const unsigned short *pcm, int count, int stride, int *hist, int hist_len)
{
    int i;
    int total = 0;

    if (pcm == 0 || hist == 0 || count <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (i = 0; i < count; ++i) {
        unsigned int word = pcm[i];
        unsigned int mask = 0x80u;
        int eee = 7;
        int abcd_shift;
        int abcd;
        int magnitude;
        int signed_value;
        int idx;
        int current;

        while ((word & mask) == 0u && eee > 0) {
            --eee;
            mask >>= 1;
        }

        abcd_shift = (eee > 3) ? (eee - 3) : 0;
        abcd = (int)((word >> abcd_shift) & 0x0Fu);
        magnitude = (abcd + 1) << eee;
        signed_value = (word & 0x100u) ? -magnitude : magnitude;
        idx = (int)(((unsigned int)i * (unsigned int)stride) % (unsigned int)hist_len);
        current = *(hist + idx);

        if (signed_value > current) {
            current += (signed_value - current + 1) / 2;
        } else {
            current -= (current - signed_value + 2) / 3;
        }

        *(hist + idx) = current;
    }

    i = 0;
    while (i < hist_len) {
        total += hist[i];
        ++i;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_histogram_from_pcm(const unsigned short *pcm, int count, int stride, int *hist, int hist_len)
{
    int total = 0;

    if (pcm == 0 || hist == 0 || count <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int i = 0; i < count; ++i) {
        unsigned int word = pcm[i];
        unsigned int mask = 0x80u;
        int eee = 7;

        while ((word & mask) == 0u && eee > 0) {
            --eee;
            mask >>= 1;
        }

        int abcd_shift = (eee > 3) ? (eee - 3) : 0;
        int abcd = (int)((word >> abcd_shift) & 0x0Fu);
        int magnitude = (abcd + 1) << eee;
        int signed_value = (word & 0x100u) ? -magnitude : magnitude;

        int idx = (int)(((unsigned int)i * (unsigned int)stride) % (unsigned int)hist_len);
        int current = hist[idx];

        if (signed_value > current) {
            current += (signed_value - current + 1) / 2;
        } else {
            current -= (current - signed_value + 2) / 3;
        }

        hist[idx] = current;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)hist_len);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < hist_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_len - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(hist + i), vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    total = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    return total;
}

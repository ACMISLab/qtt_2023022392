/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3642
 * Dataset record id: teacher::codenet_8b97b6f6593faef0_variant_a::grounded_direct_v1
 * sample_id: codenet_8b97b6f6593faef0_variant_a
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
int stride_alpha_profile(const char *word, int n, int stride, int *bins, int bin_count) {
    if (word == 0 || bins == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count; ++i) {
        bins[i] = 0;
    }

    int checksum = 0;
    const unsigned char *p = (const unsigned char *)word;

    for (int i = 0; i < n; i += stride) {
        unsigned char c = *(p + i);
        int idx = -1;

        if (c >= 'a' && c <= 'z') {
            idx = (int)(c - 'a');
        } else if (c >= 'A' && c <= 'Z') {
            idx = (int)(c - 'A');
        }

        if (idx >= 0) {
            idx %= bin_count;
            bins[idx] += 1;
            if (bins[idx] > 1) {
                checksum += bins[idx] * (idx + 1);
            } else {
                checksum -= idx;
            }
        } else {
            checksum -= 1;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_alpha_profile(const char *word, int n, int stride, int *bins, int bin_count)
{
    if (word == 0 || bins == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(bins + i, vz, vl);
        i += (int)vl;
    }

    int letter_counts[26];
    for (int i = 0; i < 26; ++i) {
        letter_counts[i] = 0;
    }

    int non_letter = 0;

    const int total = (n + stride - 1) / stride;
    const unsigned char *p = (const unsigned char *)word;
    const int8_t *base = (const int8_t *)p;
    ptrdiff_t byte_stride = (ptrdiff_t)stride;

    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - idx));
        vint8m1_t vc = __riscv_vlse8_v_i8m1(base, byte_stride, vl);
        vc = __riscv_vor_vx_i8m1(vc, 0x20, vl);

        vbool8_t m_ge_a = __riscv_vmsge_vx_i8m1_b8(vc, (int8_t)'a', vl);
        vbool8_t m_lt_z1 = __riscv_vmslt_vx_i8m1_b8(vc, (int8_t)('z' + 1), vl);
        vbool8_t m_letter = __riscv_vmand_mm_b8(m_ge_a, m_lt_z1, vl);

        size_t letter_v = __riscv_vcpop_m_b8(m_letter, vl);
        non_letter += (int)vl - (int)letter_v;

        for (int k = 0; k < 26; ++k) {
            vbool8_t mk = __riscv_vmseq_vx_i8m1_b8(vc, (int8_t)('a' + k), vl);
            mk = __riscv_vmand_mm_b8(mk, m_letter, vl);
            letter_counts[k] += (int)__riscv_vcpop_m_b8(mk, vl);
        }

        base += (ptrdiff_t)vl * byte_stride;
        idx += (int)vl;
    }

    for (int k = 0; k < 26; ++k) {
        int v = letter_counts[k];
        if (v) {
            bins[k % bin_count] += v;
        }
    }

    int checksum = -non_letter;
    for (int b = 0; b < bin_count; ++b) {
        int m = bins[b];
        if (m > 0) {
            int tri = (m * (m + 1)) / 2;
            checksum += (b + 1) * tri - (2 * b + 1);
        }
    }

    return checksum;
}

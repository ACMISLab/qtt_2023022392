/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2913
 * Dataset record id: teacher::codenet_6b8f46c86952a8bc_simple_seed::grounded_direct_v1
 * sample_id: codenet_6b8f46c86952a8bc_simple_seed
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
char *ConvertDecToBinString(unsigned int dec_num, char *bin_num_str) {
    int len = 0;
    unsigned int x = dec_num;

    if (x == 0U) {
        bin_num_str[0] = '0';
        bin_num_str[1] = '\0';
        return bin_num_str;
    }

    while (x) {
        ++len;
        x >>= 1;
    }

    bin_num_str[len] = '\0';
    while (len > 0) {
        bin_num_str[len - 1] = (char)('0' + (dec_num & 1U));
        dec_num >>= 1;
        --len;
    }

    return bin_num_str;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * ConvertDecToBinString(unsigned int dec_num, char *bin_num_str)
{
    int len = 0;
    unsigned int x = dec_num;

    if (x == 0U) {
        bin_num_str[0] = '0';
        bin_num_str[1] = '\0';
        return bin_num_str;
    }

    while (x) {
        ++len;
        x >>= 1;
    }

    bin_num_str[len] = '\0';

    char *dst = bin_num_str;
    int remaining = len;
    int bitpos = len - 1;

    while (remaining > 0 && (((size_t)dst) & 3u) != 0u) {
        *dst++ = (char)('0' + ((dec_num >> bitpos) & 1u));
        --bitpos;
        --remaining;
    }

    int words = remaining >> 2;
    if (words > 0) {
        int32_t packed_words[8];
        for (int w = 0; w < words; ++w) {
            unsigned int b0 = (dec_num >> bitpos) & 1u; --bitpos;
            unsigned int b1 = (dec_num >> bitpos) & 1u; --bitpos;
            unsigned int b2 = (dec_num >> bitpos) & 1u; --bitpos;
            unsigned int b3 = (dec_num >> bitpos) & 1u; --bitpos;
            packed_words[w] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }

        int32_t *wdst = (int32_t *)dst;
        const int32_t ascii0 = (int32_t)0x30303030;
        size_t vl = __riscv_vsetvl_e32m1((size_t)words);
        vint32m1_t v = __riscv_vle32_v_i32m1(packed_words, vl);
        v = __riscv_vadd_vx_i32m1(v, ascii0, vl);
        __riscv_vse32_v_i32m1(wdst, v, vl);

        dst += (words << 2);
        remaining -= (words << 2);
    }

    while (remaining > 0) {
        *dst++ = (char)('0' + ((dec_num >> bitpos) & 1u));
        --bitpos;
        --remaining;
    }

    return bin_num_str;
}

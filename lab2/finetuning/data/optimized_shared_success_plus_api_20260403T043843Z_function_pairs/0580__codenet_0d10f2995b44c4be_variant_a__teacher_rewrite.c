/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0580
 * Dataset record id: teacher::codenet_0d10f2995b44c4be_variant_a::skeleton_first_v1
 * sample_id: codenet_0d10f2995b44c4be_variant_a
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
int strided_char_profile_distance(const unsigned char *word1,
                                 const unsigned char *word2,
                                 int length,
                                 int stride,
                                 const int *weights) {
    int balance[256];
    int equal_count = 0;
    int score = 0;

    if (word1 == 0 || word2 == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < 256; ++i) {
        balance[i] = 0;
    }

    for (int i = 0; i < length; ++i) {
        int pos = i * stride;
        unsigned char c1 = word1[pos];
        unsigned char c2 = word2[pos];

        balance[(int)c1] += 1;
        balance[(int)c2] -= 1;

        if (c1 == c2) {
            equal_count += 1;
        }
    }

    for (int i = 0; i < 256; ++i) {
        int d = balance[i];
        int w = weights ? weights[i] : 1;

        if (d < 0) {
            d = -d;
        }
        if (w < 1) {
            w = 1;
        }
        if (d != 0) {
            score += d * w;
        }
    }

    if (equal_count == length) {
        return 0;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_char_profile_distance(const unsigned char *word1, const unsigned char *word2, int length, int stride, const int *weights)
{
    int balance[256];
    int equal_count = 0;
    int score = 0;

    if (word1 == 0 || word2 == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < 256; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(balance + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < length; ++i) {
        int pos = i * stride;
        unsigned char c1 = word1[pos];
        unsigned char c2 = word2[pos];

        balance[(int)c1] += 1;
        balance[(int)c2] -= 1;

        if (c1 == c2) {
            equal_count += 1;
        }
    }

    for (int i = 0; i < 256; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
        vint32m1_t vb = __riscv_vle32_v_i32m1(balance + i, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vb, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vb, __riscv_vneg_v_i32m1(vb, vl), mneg, vl);

        vint32m1_t vterm;
        if (weights != 0) {
            vint32m1_t vw = __riscv_vle32_v_i32m1(weights + i, vl);
            vbool32_t mlt1 = __riscv_vmslt_vx_i32m1_b32(vw, 1, vl);
            vw = __riscv_vmerge_vvm_i32m1(vw, __riscv_vmv_v_x_i32m1(1, vl), mlt1, vl);
            vterm = __riscv_vmul_vv_i32m1(vabs, vw, vl);
        } else {
            vterm = vabs;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vterm, vzero, vl);
        score += __riscv_vmv_x_s_i32m1_i32(vsum);

        i += (int)vl;
    }

    if (equal_count == length) {
        return 0;
    }

    return score;
}

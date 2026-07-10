/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0519
 * Dataset record id: teacher::codenet_1038edf711a9e654_variant_a::grounded_direct_v1
 * sample_id: codenet_1038edf711a9e654_variant_a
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
int detect_strided_rare_transitions(const unsigned char *data, int n, int stride, int *hist256, int *tag)
{
    if (data == 0 || hist256 == 0 || tag == 0 || n <= 0 || stride <= 0) return -1;

    int i;
    for (i = 0; i < 256; ++i) hist256[i] = 0;

    for (i = 0; i < n; i += stride) {
        unsigned char v = *(data + i);
        hist256[v] = hist256[v] + 1;
    }

    int score = 0;
    int rare_run = 0;
    for (i = 0; i < n; ++i) {
        unsigned char v = *(data + i);
        int rare = hist256[v] <= 1;

        if (rare) {
            rare_run += 1;
            if (i == 0 || v != *(data + i - 1)) {
                tag[i] = 1;
                score += (int)v + rare_run;
            } else {
                tag[i] = 0;
            }
        } else {
            if (rare_run > 0) score -= rare_run;
            rare_run = 0;
            tag[i] = 0;
        }
    }

    for (i = 1; i < n; ++i) {
        if (tag[i] && tag[i - 1]) tag[i] = 0;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_strided_rare_transitions(const unsigned char *data, int n, int stride, int *hist256, int *tag)
{
    if (data == 0 || hist256 == 0 || tag == 0 || n <= 0 || stride <= 0) return -1;

    int i = 0;
    for (i = 0; i < 256; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hist256 + i, vzero, vl);
        i += (int)vl;
    }

    for (i = 0; i < n; i += stride) {
        unsigned char v = *(data + i);
        hist256[v] = hist256[v] + 1;
    }

    int score = 0;
    int rare_run = 0;
    for (i = 0; i < n; ++i) {
        unsigned char v = *(data + i);
        int rare = hist256[v] <= 1;

        if (rare) {
            rare_run += 1;
            if (i == 0 || v != *(data + i - 1)) {
                tag[i] = 1;
                score += (int)v + rare_run;
            } else {
                tag[i] = 0;
            }
        } else {
            if (rare_run > 0) score -= rare_run;
            rare_run = 0;
            tag[i] = 0;
        }
    }

    for (i = 1; i < n; ++i) {
        if (tag[i] && tag[i - 1]) tag[i] = 0;
    }

    return score;
}

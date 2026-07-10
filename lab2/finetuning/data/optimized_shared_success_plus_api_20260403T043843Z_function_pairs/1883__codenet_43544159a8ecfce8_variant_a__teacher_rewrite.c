/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1883
 * Dataset record id: teacher::codenet_43544159a8ecfce8_variant_a::grounded_direct_v1
 * sample_id: codenet_43544159a8ecfce8_variant_a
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
int score_strided_last_occurrence(const unsigned char *data, int size, int stride, int near_gap) {
    if (data == 0 || size <= 0 || stride <= 0) return 0;
    if (near_gap < 1) near_gap = 1;

    int last_pos[256];
    for (int c = 0; c < 256; ++c) {
        last_pos[c] = -1;
    }

    int score = 0;
    int repeat_count = 0;

    for (int i = 0; i < size; i += stride) {
        unsigned char v = *(data + i);
        int prev = last_pos[v];

        if (prev >= 0) {
            int gap = i - prev;
            if (gap <= near_gap) {
                score += near_gap + 1 - gap;
            } else {
                score -= gap - near_gap;
            }
            repeat_count += 1;
        } else {
            score += 1;
        }

        last_pos[v] = i;
    }

    return score + repeat_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_last_occurrence(const unsigned char *data, int size, int stride, int near_gap)
{
    if (data == 0 || size <= 0 || stride <= 0) return 0;
    if (near_gap < 1) near_gap = 1;

    int last_pos[256];
    for (int c = 0; c < 256;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - c));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(last_pos + c, vneg1, vl);
        c += (int)vl;
    }

    int score = 0;
    int repeat_count = 0;

    for (int i = 0; i < size; i += stride) {
        unsigned char v = data[i];
        int prev = last_pos[v];

        if (prev >= 0) {
            int gap = i - prev;
            if (gap <= near_gap) {
                score += near_gap + 1 - gap;
            } else {
                score -= gap - near_gap;
            }
            repeat_count += 1;
        } else {
            score += 1;
        }

        last_pos[v] = i;
    }

    return score + repeat_count;
}

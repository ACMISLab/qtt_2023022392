/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6540
 * Dataset record id: teacher::codenet_1e6fad351ae0e21e_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1e6fad351ae0e21e_variant_a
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
int choose_trust_anchor(const int *trust_pairs,
                        int trust_count,
                        int person_count,
                        int pair_stride,
                        int min_incoming,
                        int *incoming,
                        int *outgoing) {
    if (trust_pairs == 0 || incoming == 0 || outgoing == 0 ||
        trust_count < 0 || person_count <= 0 || pair_stride < 2) {
        return -1;
    }

    for (int i = 0; i < person_count; ++i) {
        incoming[i] = 0;
        outgoing[i] = 0;
    }

    for (int i = 0; i < trust_count; ++i) {
        const int *record = trust_pairs + i * pair_stride;
        int from = record[0];
        int to = record[1];

        if ((unsigned)from < (unsigned)person_count &&
            (unsigned)to < (unsigned)person_count &&
            from != to) {
            outgoing[from] += 1;
            incoming[to] += 1;
        }
    }

    int best = -1;
    int best_score = 0;

    for (int i = 0; i < person_count; ++i) {
        if (incoming[i] < min_incoming) {
            continue;
        }

        int score = incoming[i] - (outgoing[i] * 2);
        if (best < 0 ||
            score > best_score ||
            (score == best_score && outgoing[i] < outgoing[best]) ||
            (score == best_score && outgoing[i] == outgoing[best] && i < best)) {
            best = i;
            best_score = score;
        }
    }

    if (best < 0 || outgoing[best] > incoming[best] / 2) {
        return -1;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_trust_anchor(const int *trust_pairs, int trust_count, int person_count, int pair_stride, int min_incoming, int *incoming, int *outgoing)
{
    if (trust_pairs == 0 || incoming == 0 || outgoing == 0 ||
        trust_count < 0 || person_count <= 0 || pair_stride < 2) {
        return -1;
    }

    for (int i = 0; i < person_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(person_count - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(incoming + i, vzero, vl);
        __riscv_vse32_v_i32m1(outgoing + i, vzero, vl);
        i += (int)vl;
    }

    for (int i = 0; i < trust_count; ++i) {
        const int *record = trust_pairs + (ptrdiff_t)i * (ptrdiff_t)pair_stride;
        int from = record[0];
        int to = record[1];

        if ((unsigned)from < (unsigned)person_count &&
            (unsigned)to < (unsigned)person_count &&
            from != to) {
            outgoing[from] += 1;
            incoming[to] += 1;
        }
    }

    int best = -1;
    int best_score = 0;

    for (int i = 0; i < person_count; ++i) {
        if (incoming[i] < min_incoming) {
            continue;
        }

        int score = incoming[i] - (outgoing[i] * 2);
        if (best < 0 ||
            score > best_score ||
            (score == best_score && outgoing[i] < outgoing[best]) ||
            (score == best_score && outgoing[i] == outgoing[best] && i < best)) {
            best = i;
            best_score = score;
        }
    }

    if (best < 0 || outgoing[best] > incoming[best] / 2) {
        return -1;
    }

    return best;
}

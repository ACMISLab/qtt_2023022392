/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3585
 * Dataset record id: teacher::codenet_8972148c74b6378b_variant_a::grounded_direct_v1
 * sample_id: codenet_8972148c74b6378b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_overlap_reduce(const int *a, const int *b, int n, int stride) {
    if (!a || !b || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    int miss_sum = 0;
    int last_matched = 0;
    int have_last = 0;

    for (int i = 0; i < n; i += stride) {
        int ai = *(a + i);
        int found = -1;

        for (int j = 0; j < n; ++j) {
            if (ai == *(b + j)) {
                found = j;
                break;
            }
        }

        if (found < 0) {
            miss_sum += (ai >= 0) ? ai : -ai;
            continue;
        }

        score += (found == i) ? 3 : 1;
        if (found != i && ((found > i && ai >= 0) || (found < i && ai < 0))) {
            score += 1;
        }

        if (have_last) {
            int delta = ai - last_matched;
            if (delta > 0) {
                score += 1;
            } else if (delta < 0) {
                score -= 1;
            }
        }
        last_matched = ai;
        have_last = 1;
    }

    return score - miss_sum / (n + 1);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_overlap_reduce(const int *a, const int *b, int n, int stride)
{
    if (!a || !b || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    int miss_sum = 0;
    int last_matched = 0;
    int have_last = 0;

    const int32_t *b32 = (const int32_t *)b;
    for (int i = 0; i < n; i += stride) {
        int ai = a[i];
        int found = -1;

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vb = __riscv_vle32_v_i32m1(b32 + j, vl);
            vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vb, (int32_t)ai, vl);
            long first = __riscv_vfirst_m_b32(eq, vl);
            if (first >= 0) {
                found = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        if (found < 0) {
            miss_sum += (ai >= 0) ? ai : -ai;
            continue;
        }

        score += (found == i) ? 3 : 1;
        if (found != i && ((found > i && ai >= 0) || (found < i && ai < 0))) {
            score += 1;
        }

        if (have_last) {
            int delta = ai - last_matched;
            if (delta > 0) {
                score += 1;
            } else if (delta < 0) {
                score -= 1;
            }
        }
        last_matched = ai;
        have_last = 1;
    }

    return score - miss_sum / (n + 1);
}

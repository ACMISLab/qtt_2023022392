/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0441
 * Dataset record id: teacher::codenet_0a5802c410b33e28_variant_a::grounded_direct_v1
 * sample_id: codenet_0a5802c410b33e28_variant_a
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
int strided_match_reduce(const int *a, const int *b, int n, int stride, int *exact_hits, int *shift_hits) {
    if (a == 0 || b == 0 || exact_hits == 0 || shift_hits == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int exact = 0;
    int shifted = 0;
    int score = 0;

    for (int i = 0; i < n; i += stride) {
        int ai = *(a + i);
        int bi = *(b + i);

        if (ai == bi) {
            ++exact;
            score += ai;
        } else if (ai > bi) {
            score += ai - bi;
        } else {
            score -= bi - ai;
        }

        int found = 0;
        for (int j = i + stride; j < n; j += stride) {
            if (ai == *(b + j)) {
                ++shifted;
                score += (j - i);
                found = 1;
                break;
            }
        }

        if (!found) {
            for (int j = i - stride; j >= 0; j -= stride) {
                if (ai == *(b + j)) {
                    ++shifted;
                    score -= (i - j);
                    break;
                }
            }
        }
    }

    *exact_hits = exact;
    *shift_hits = shifted;
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_match_reduce(const int *a, const int *b, int n, int stride, int *exact_hits, int *shift_hits)
{
    if (a == 0 || b == 0 || exact_hits == 0 || shift_hits == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int exact = 0;
    int shifted = 0;
    int score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int ai = a[i];
        int bi = b[i];

        if (ai == bi) {
            ++exact;
            score += ai;
        } else if (ai > bi) {
            score += ai - bi;
        } else {
            score -= bi - ai;
        }

        int found = 0;

        {
            int j = i + stride;
            while (j < n) {
                int remaining = (n - j + stride - 1) / stride;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vb = __riscv_vlse32_v_i32m1(b + j, byte_stride, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
                long first = __riscv_vfirst_m_b32(m, vl);
                if (first >= 0) {
                    int match_j = j + (int)first * stride;
                    ++shifted;
                    score += (match_j - i);
                    found = 1;
                    break;
                }
                j += (int)vl * stride;
            }
        }

        if (!found) {
            int j = i - stride;
            while (j >= 0) {
                int remaining = j / stride + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vb = __riscv_vlse32_v_i32m1(b + j, -byte_stride, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
                long first = __riscv_vfirst_m_b32(m, vl);
                if (first >= 0) {
                    int match_j = j - (int)first * stride;
                    ++shifted;
                    score -= (i - match_j);
                    break;
                }
                j -= (int)vl * stride;
            }
        }
    }

    *exact_hits = exact;
    *shift_hits = shifted;
    return score;
}

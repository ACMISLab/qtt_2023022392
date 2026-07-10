/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2502
 * Dataset record id: teacher::codenet_5a9a854a4bdf49fa_variant_a::grounded_direct_v1
 * sample_id: codenet_5a9a854a4bdf49fa_variant_a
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
int digit_backoff_chain(const int *values, int n, int *score, int score_len) {
    if (values == 0 || score == 0 || n <= 0 || score_len <= 0) {
        return 0;
    }

    for (int i = 0; i < score_len; ++i) {
        score[i] = 0;
    }

    int updates = 0;
    for (int idx = 0; idx < n; ++idx) {
        int x = values[idx];
        if (x < 0) {
            continue;
        }
        if (x >= score_len) {
            x = score_len - 1;
        }

        int best = 0;
        for (int d = 0; d <= 9; ++d) {
            int prev = x - d;
            if (prev >= 0) {
                int cand = score[prev] + 1;
                if (cand > best) {
                    best = cand;
                }
            }
        }

        if (best > score[x]) {
            score[x] = best;
            ++updates;
        }

        for (int pos = x + 10; pos < score_len; pos += 10) {
            int cand = score[pos - 10] - 1;
            if (cand > score[pos]) {
                score[pos] = cand;
                ++updates;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < score_len; i += 2) {
        if (score[i] > 0) {
            sum += score[i];
        }
    }

    return sum + updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_backoff_chain(const int *values, int n, int *score, int score_len)
{
    if (values == 0 || score == 0 || n <= 0 || score_len <= 0) {
        return 0;
    }

    int i = 0;
    for (; i < score_len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(score_len - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(score + i), vz, vl);
        i += (int)vl;
    }

    int updates = 0;
    for (int idx = 0; idx < n; ++idx) {
        int x = values[idx];
        if (x < 0) {
            continue;
        }
        if (x >= score_len) {
            x = score_len - 1;
        }

        int best = 0;
        for (int d = 0; d <= 9; ++d) {
            int prev = x - d;
            if (prev >= 0) {
                int cand = score[prev] + 1;
                if (cand > best) {
                    best = cand;
                }
            }
        }

        if (best > score[x]) {
            score[x] = best;
            ++updates;
        }

        for (int pos = x + 10; pos < score_len; pos += 10) {
            int cand = score[pos - 10] - 1;
            if (cand > score[pos]) {
                score[pos] = cand;
                ++updates;
            }
        }
    }

    const unsigned long len_even = ((unsigned long)score_len + 1UL) / 2UL;
    const ptrdiff_t even_stride = (ptrdiff_t)(2 * (int)sizeof(int));
    const size_t vl = __riscv_vsetvl_e32m1((size_t)len_even);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = vzero;

    unsigned long e = 0;
    for (; e + (unsigned long)vl <= len_even; e += (unsigned long)vl) {
        const int32_t *base = (const int32_t *)(score + (int)(2UL * e));
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, even_stride, vl);
        vint32m1_t vpos = __riscv_vmax_vx_i32m1(v, 0, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vpos, vl);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int sum = __riscv_vmv_x_s_i32m1_i32(red);

    for (; e < len_even; ++e) {
        int v = score[(int)(2UL * e)];
        if (v > 0) {
            sum += v;
        }
    }

    return sum + updates;
}

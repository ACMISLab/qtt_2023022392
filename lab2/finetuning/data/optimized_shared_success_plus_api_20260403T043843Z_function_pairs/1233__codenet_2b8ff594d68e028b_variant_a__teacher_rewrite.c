/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1233
 * Dataset record id: teacher::codenet_2b8ff594d68e028b_variant_a::grounded_direct_v1
 * sample_id: codenet_2b8ff594d68e028b_variant_a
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
int strided_local_alignment_score(const int *a, int a_len, int a_stride,
                                  const int *b, int b_len, int *dp) {
    int i, j;
    int global_best = 0;

    if (!a || !b || !dp || a_len <= 0 || b_len <= 0) {
        return 0;
    }
    if (a_stride <= 0) {
        a_stride = 1;
    }

    for (j = 0; j <= b_len; ++j) {
        dp[j] = 0;
    }

    for (i = 1; i <= a_len; ++i) {
        int prev_diag = 0;
        int row_best = 0;
        int ai = a[(i - 1) * a_stride];

        for (j = 1; j <= b_len; ++j) {
            int up_prev = dp[j];
            int diag = prev_diag + ((ai == b[j - 1]) ? 3 : -2);
            int up = up_prev - 1;
            int left = dp[j - 1] - 1;
            int best = diag;

            if (up > best) {
                best = up;
            }
            if (left > best) {
                best = left;
            }
            if (best < 0) {
                best = 0;
            }

            dp[j] = best;
            prev_diag = up_prev;

            if (best > row_best) {
                row_best = best;
            }
        }

        if (row_best > global_best) {
            global_best = row_best;
        }
    }

    return global_best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_local_alignment_score(const int *a, int a_len, int a_stride,
                                  const int *b, int b_len, int *dp) {
    int i, j;
    int global_best = 0;

    if (!a || !b || !dp || a_len <= 0 || b_len <= 0) {
        return 0;
    }
    if (a_stride <= 0) {
        a_stride = 1;
    }

    const int dp_len = b_len + 1;
    for (j = 0; j < dp_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(dp_len - j));
        __riscv_vse32_v_i32m1(dp + j, __riscv_vmv_v_x_i32m1(0, vl), vl);
        j += (int)vl;
    }

    for (i = 1; i <= a_len; ++i) {
        int prev_diag = 0;
        int row_best = 0;
        const int ai = a[(i - 1) * a_stride];

        for (j = 1; j <= b_len; ++j) {
            const int up_prev = dp[j];
            const int diag = prev_diag + ((ai == b[j - 1]) ? 3 : -2);
            const int up = up_prev - 1;
            const int left = dp[j - 1] - 1;
            int best = diag;

            if (up > best) {
                best = up;
            }
            if (left > best) {
                best = left;
            }
            if (best < 0) {
                best = 0;
            }

            dp[j] = best;
            prev_diag = up_prev;

            if (best > row_best) {
                row_best = best;
            }
        }

        if (row_best > global_best) {
            global_best = row_best;
        }
    }

    return global_best;
}

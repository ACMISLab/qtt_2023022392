/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1275
 * Dataset record id: teacher::codenet_2d672176a4772071_variant_b::grounded_direct_v1
 * sample_id: codenet_2d672176a4772071_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int select_rows_with_block_score(const int matrix[10][10], int n, int chosen_rows[10], int *best_score)
{
    if (!matrix || !chosen_rows || !best_score || n <= 0 || n > 10) {
        return -1;
    }

    int idx[10];
    int best_idx[10];
    for (int i = 0; i < n; ++i) {
        idx[i] = i;
        best_idx[i] = i;
    }

    long long best = 0;
    int has_best = 0;

    while (1) {
        long long score = 0;

        for (int a = 0; a < n; ++a) {
            int r = idx[a];
            for (int c = 1; c < 9; ++c) {
                score += matrix[r][c - 1] + 2LL * matrix[r][c] + matrix[r][c + 1];
            }
        }

        for (int a = 1; a < n; ++a) {
            int r0 = idx[a - 1];
            int r1 = idx[a];
            for (int c = 0; c < 10; ++c) {
                int d = matrix[r1][c] - matrix[r0][c];
                if (d < 0) {
                    d = -d;
                }
                score -= d;
            }
        }

        if (!has_best || score > best) {
            has_best = 1;
            best = score;
            for (int i = 0; i < n; ++i) {
                best_idx[i] = idx[i];
            }
        }

        int pos = n - 1;
        while (pos >= 0 && idx[pos] == 10 - n + pos) {
            --pos;
        }
        if (pos < 0) {
            break;
        }

        ++idx[pos];
        for (int j = pos + 1; j < n; ++j) {
            idx[j] = idx[j - 1] + 1;
        }
    }

    for (int i = 0; i < n; ++i) {
        chosen_rows[i] = best_idx[i];
    }

    if (best > 2147483647LL) {
        *best_score = 2147483647;
    } else if (best < (-2147483647LL - 1LL)) {
        *best_score = -2147483647 - 1;
    } else {
        *best_score = (int)best;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_rows_with_block_score(const int matrix[10][10], int n, int chosen_rows[10], int *best_score)
{
    if (!matrix || !chosen_rows || !best_score || n <= 0 || n > 10) {
        return -1;
    }

    int idx[10];
    int best_idx[10];
    for (int i = 0; i < n; ++i) {
        idx[i] = i;
        best_idx[i] = i;
    }

    long long best = 0;
    int has_best = 0;

    while (1) {
        size_t vl10 = __riscv_vsetvl_e64m8((size_t)10);
        vint64m8_t score_v = __riscv_vmv_v_x_i64m8(0, vl10);

        for (int a = 0; a < n; ++a) {
            int r = idx[a];
            const int *row = matrix[r];
            size_t vl8 = __riscv_vsetvl_e32m4((size_t)8);
            vint32m4_t v_left = __riscv_vle32_v_i32m4((const int32_t *)(row + 0), vl8);
            vint32m4_t v_mid = __riscv_vle32_v_i32m4((const int32_t *)(row + 1), vl8);
            vint32m4_t v_right = __riscv_vle32_v_i32m4((const int32_t *)(row + 2), vl8);

            size_t vl8_w = __riscv_vsetvl_e64m8(vl8);
            vint64m8_t left64 = __riscv_vsext_vf2_i64m8(v_left, vl8_w);
            vint64m8_t mid64 = __riscv_vsext_vf2_i64m8(v_mid, vl8_w);
            vint64m8_t right64 = __riscv_vsext_vf2_i64m8(v_right, vl8_w);

            mid64 = __riscv_vadd_vv_i64m8(mid64, mid64, vl8_w);
            vint64m8_t sum = __riscv_vadd_vv_i64m8(left64, right64, vl8_w);
            sum = __riscv_vadd_vv_i64m8(sum, mid64, vl8_w);
            score_v = __riscv_vadd_vv_i64m8(score_v, sum, vl8_w);
        }

        for (int a = 1; a < n; ++a) {
            int r0 = idx[a - 1];
            int r1 = idx[a];
            const int *row0 = matrix[r0];
            const int *row1 = matrix[r1];
            size_t vl10_n = __riscv_vsetvl_e32m4((size_t)10);
            vint32m4_t v0 = __riscv_vle32_v_i32m4((const int32_t *)row0, vl10_n);
            vint32m4_t v1 = __riscv_vle32_v_i32m4((const int32_t *)row1, vl10_n);
            vint32m4_t diff = __riscv_vsub_vv_i32m4(v1, v0, vl10_n);
            vbool8_t neg_mask = __riscv_vmslt_vx_i32m4_b8(diff, 0, vl10_n);
            vint32m4_t neg = __riscv_vneg_v_i32m4(diff, vl10_n);
            vint32m4_t absd = __riscv_vmerge_vvm_i32m4(diff, neg, neg_mask, vl10_n);

            size_t vl10_w = __riscv_vsetvl_e64m8(vl10_n);
            vint64m8_t abs64 = __riscv_vsext_vf2_i64m8(absd, vl10_w);
            score_v = __riscv_vsub_vv_i64m8(score_v, abs64, vl10_w);
        }

        vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
        vl10 = __riscv_vsetvl_e64m8((size_t)10);
        vint64m1_t score_red = __riscv_vredsum_vs_i64m8_i64m1(score_v, zero, vl10);
        long long score = (long long)__riscv_vmv_x_s_i64m1_i64(score_red);

        if (!has_best || score > best) {
            has_best = 1;
            best = score;
            for (int i = 0; i < n; ++i) {
                best_idx[i] = idx[i];
            }
        }

        int pos = n - 1;
        while (pos >= 0 && idx[pos] == 10 - n + pos) {
            --pos;
        }
        if (pos < 0) {
            break;
        }

        ++idx[pos];
        for (int j = pos + 1; j < n; ++j) {
            idx[j] = idx[j - 1] + 1;
        }
    }

    for (int i = 0; i < n; ++i) {
        chosen_rows[i] = best_idx[i];
    }

    if (best > 2147483647LL) {
        *best_score = 2147483647;
    } else if (best < (-2147483647LL - 1LL)) {
        *best_score = -2147483647 - 1;
    } else {
        *best_score = (int)best;
    }

    return 0;
}

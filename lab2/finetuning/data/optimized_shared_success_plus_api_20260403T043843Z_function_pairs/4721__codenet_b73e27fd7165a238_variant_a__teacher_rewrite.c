/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4721
 * Dataset record id: teacher::codenet_b73e27fd7165a238_variant_a::grounded_direct_v1
 * sample_id: codenet_b73e27fd7165a238_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int pick_low_conflict_column(const int *board, int n, int row) {
    if (board == 0 || n <= 0 || row < 0 || row >= n) {
        return -1;
    }

    int best_col = -1;
    int best_score = 0x7fffffff;
    int row_base = row * n;

    for (int col = 0; col < n; ++col) {
        if (board[row_base + col] != 0) {
            continue;
        }

        int score = 0;

        for (int j = 0; j < col; ++j) {
            score += (board[row_base + j] != 0);
        }

        for (int r = row - 1, c = col - 1; r >= 0 && c >= 0; --r, --c) {
            if (board[r * n + c] != 0) {
                score += 2;
            }
        }

        for (int r = row + 1, c = col - 1; r < n && c >= 0; ++r, --c) {
            if (board[r * n + c] != 0) {
                score += 2;
            }
        }

        int parity_hits = 0;
        const int *p = board + ((row & 1) * n + col);
        for (int r = (row & 1); r < n; r += 2, p += 2 * n) {
            parity_hits += (*p != 0);
        }
        if (parity_hits > 0) {
            score += parity_hits;
        }

        if (score < best_score || (score == best_score && (best_col < 0 || col < best_col))) {
            best_score = score;
            best_col = col;
        }
    }

    return best_col;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pick_low_conflict_column(const int *board, int n, int row)
{
    if (board == 0 || n <= 0 || row < 0 || row >= n) {
        return -1;
    }

    int best_col = -1;
    int best_score = 0x7fffffff;
    int row_base = row * n;

    for (int col = 0; col < n; ++col) {
        if (board[row_base + col] != 0) {
            continue;
        }

        int score = 0;

        if (col > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)col);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            int j = 0;
            for (; j + (int)vl <= col; j += (int)vl) {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(board + row_base + j), vl);
                vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                vint32m1_t vcnt = __riscv_vadd_vx_i32m1_m(mnz, vzero, 1, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
            }

            int rem = col - j;
            if (rem > 0) {
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);
                vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(board + row_base + j), vl);
                vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                vint32m1_t vcnt = __riscv_vadd_vx_i32m1_m(mnz, vzero, 1, vl);
                vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vcnt, vl);
            }

            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            int32_t tmp = 0;
            __riscv_vse32_v_i32m1(&tmp, vsum, 1);
            score += (int)tmp;
        }

        for (int r = row - 1, c = col - 1; r >= 0 && c >= 0; --r, --c) {
            if (board[r * n + c] != 0) {
                score += 2;
            }
        }

        for (int r = row + 1, c = col - 1; r < n && c >= 0; ++r, --c) {
            if (board[r * n + c] != 0) {
                score += 2;
            }
        }

        int parity_hits = 0;
        const int *p = board + ((row & 1) * n + col);
        for (int r = (row & 1); r < n; r += 2, p += 2 * n) {
            parity_hits += (*p != 0);
        }
        if (parity_hits > 0) {
            score += parity_hits;
        }

        if (score < best_score || (score == best_score && (best_col < 0 || col < best_col))) {
            best_score = score;
            best_col = col;
        }
    }

    return best_col;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2339
 * Dataset record id: teacher::codenet_54f0e83f926dda84_variant_b::grounded_direct_v1
 * sample_id: codenet_54f0e83f926dda84_variant_b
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
int count_block_combinations(const int mat[10][10], int choose, int min_score) {
    int used[10] = {0};
    int path_col[10] = {0};
    int next_col[10] = {0};
    int partial_score[11] = {0};
    int depth = 0;
    int prev = -1;
    int result = 0;

    if (choose <= 0 || choose > 10) {
        return 0;
    }

    next_col[0] = 0;
    while (depth >= 0) {
        int advanced = 0;

        for (int c = next_col[depth]; c < 10; ++c) {
            int block = 0;
            int r = depth;
            int r0;
            int r1;
            int c0;
            int c1;

            if (used[c] || c <= prev) {
                continue;
            }

            r0 = (r > 0) ? (r - 1) : 0;
            r1 = (r < 9) ? (r + 1) : 9;
            c0 = (c > 0) ? (c - 1) : 0;
            c1 = (c < 9) ? (c + 1) : 9;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    block += mat[rr][cc];
                }
            }

            used[c] = 1;
            path_col[depth] = c;
            partial_score[depth + 1] = partial_score[depth] + block;
            next_col[depth] = c + 1;
            prev = c;

            if (depth + 1 == choose) {
                if (partial_score[depth + 1] >= min_score) {
                    ++result;
                }
                used[c] = 0;
                prev = (depth > 0) ? path_col[depth - 1] : -1;
                continue;
            }

            ++depth;
            next_col[depth] = prev + 1;
            advanced = 1;
            break;
        }

        if (advanced) {
            continue;
        }

        if (depth == 0) {
            break;
        }

        --depth;
        used[path_col[depth]] = 0;
        prev = (depth > 0) ? path_col[depth - 1] : -1;
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_combinations(const int mat[10][10], int choose, int min_score)
{
    int used[10] = {0};
    int path_col[10] = {0};
    int next_col[10] = {0};
    int partial_score[11] = {0};
    int depth = 0;
    int prev = -1;
    int result = 0;

    if (choose <= 0 || choose > 10) {
        return 0;
    }

    next_col[0] = 0;
    while (depth >= 0) {
        int advanced = 0;

        for (int c = next_col[depth]; c < 10; ++c) {
            int block = 0;
            int r = depth;
            int r0;
            int r1;
            int c0;
            int c1;

            if (used[c] || c <= prev) {
                continue;
            }

            r0 = (r > 0) ? (r - 1) : 0;
            r1 = (r < 9) ? (r + 1) : 9;
            c0 = (c > 0) ? (c - 1) : 0;
            c1 = (c < 9) ? (c + 1) : 9;

            {
                int len = c1 - c0 + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)len);
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    const int32_t *base = (const int32_t *)&mat[rr][c0];
                    vint32m1_t vrow = __riscv_vle32_v_i32m1(base, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
                int32_t reduced;
                __riscv_vse32_v_i32m1(&reduced, vred, __riscv_vsetvl_e32m1(1));
                block = (int)reduced;
            }

            used[c] = 1;
            path_col[depth] = c;
            partial_score[depth + 1] = partial_score[depth] + block;
            next_col[depth] = c + 1;
            prev = c;

            if (depth + 1 == choose) {
                if (partial_score[depth + 1] >= min_score) {
                    ++result;
                }
                used[c] = 0;
                prev = (depth > 0) ? path_col[depth - 1] : -1;
                continue;
            }

            ++depth;
            next_col[depth] = prev + 1;
            advanced = 1;
            break;
        }

        if (advanced) {
            continue;
        }

        if (depth == 0) {
            break;
        }

        --depth;
        used[path_col[depth]] = 0;
        prev = (depth > 0) ? path_col[depth - 1] : -1;
    }

    return result;
}

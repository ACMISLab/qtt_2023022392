/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5092
 * Dataset record id: teacher::codenet_c7bd30afbd004ff7_variant_b::grounded_direct_v1
 * sample_id: codenet_c7bd30afbd004ff7_variant_b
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
int max_row_unique_sum(const int *mat, int rows, int cols) {
    if (mat == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int capped_cols = cols > 64 ? 64 : cols;
    int depth = rows < capped_cols ? rows : capped_cols;

    unsigned char used[64];
    int next_col[64];
    int chosen_col[64];
    int partial_sum[65];

    for (int i = 0; i < 64; ++i) {
        used[i] = 0;
        next_col[i] = 0;
        chosen_col[i] = -1;
    }
    partial_sum[0] = 0;

    int best = -2147483647 - 1;
    int r = 0;

    while (r >= 0) {
        if (r == depth) {
            if (partial_sum[r] > best) {
                best = partial_sum[r];
            }
            --r;
            if (r >= 0 && chosen_col[r] >= 0) {
                used[chosen_col[r]] = 0;
                chosen_col[r] = -1;
            }
            continue;
        }

        int advanced = 0;
        for (int c = next_col[r]; c < capped_cols; ++c) {
            if (used[c]) {
                continue;
            }
            used[c] = 1;
            chosen_col[r] = c;
            next_col[r] = c + 1;
            partial_sum[r + 1] = partial_sum[r] + mat[r * cols + c];
            ++r;
            if (r < depth) {
                next_col[r] = 0;
                chosen_col[r] = -1;
            }
            advanced = 1;
            break;
        }

        if (!advanced) {
            next_col[r] = 0;
            --r;
            if (r >= 0 && chosen_col[r] >= 0) {
                used[chosen_col[r]] = 0;
                chosen_col[r] = -1;
            }
        }
    }

    return best == (-2147483647 - 1) ? 0 : best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_row_unique_sum(const int *mat, int rows, int cols)
{
    if (mat == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int capped_cols = cols > 64 ? 64 : cols;
    int depth = rows < capped_cols ? rows : capped_cols;

    int used[64];
    int next_col[64];
    int chosen_col[64];
    int partial_sum[65];

    int init_i = 0;
    while (init_i < 64) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - init_i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(used + init_i, vzero, vl);
        __riscv_vse32_v_i32m1(next_col + init_i, vzero, vl);
        __riscv_vse32_v_i32m1(chosen_col + init_i, vneg1, vl);
        init_i += (int)vl;
    }
    partial_sum[0] = 0;

    int best = (-2147483647 - 1);
    int r = 0;

    while (r >= 0) {
        if (r == depth) {
            if (partial_sum[r] > best) {
                best = partial_sum[r];
            }
            --r;
            if (r >= 0 && chosen_col[r] >= 0) {
                used[chosen_col[r]] = 0;
                chosen_col[r] = -1;
            }
            continue;
        }

        int advanced = 0;
        int c = next_col[r];
        while (c < capped_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(capped_cols - c));
            vint32m1_t vused = __riscv_vle32_v_i32m1(used + c, vl);
            vbool32_t m_free = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
            long first = __riscv_vfirst_m_b32(m_free, vl);
            if (first < 0) {
                c += (int)vl;
                continue;
            }

            int cc = c + (int)first;
            used[cc] = 1;
            chosen_col[r] = cc;
            next_col[r] = cc + 1;
            partial_sum[r + 1] = partial_sum[r] + mat[r * cols + cc];
            ++r;
            if (r < depth) {
                next_col[r] = 0;
                chosen_col[r] = -1;
            }
            advanced = 1;
            break;
        }

        if (!advanced) {
            next_col[r] = 0;
            --r;
            if (r >= 0 && chosen_col[r] >= 0) {
                used[chosen_col[r]] = 0;
                chosen_col[r] = -1;
            }
        }
    }

    return best == (-2147483647 - 1) ? 0 : best;
}

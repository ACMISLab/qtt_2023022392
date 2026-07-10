/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3564
 * Dataset record id: teacher::codenet_888b3b996fcaa48e_variant_b::grounded_direct_v1
 * sample_id: codenet_888b3b996fcaa48e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int compute_diagonal_pressure_map(int n, const int board[n][n], int pressure[n][n]) {
    int r, c, i, j;
    int safe_empty_cells = 0;

    for (r = 0; r < n; ++r) {
        for (c = 0; c < n; ++c) {
            pressure[r][c] = 0;
        }
    }

    for (r = 0; r < n; ++r) {
        for (c = 0; c < n; ++c) {
            if (board[r][c] == 0) {
                continue;
            }

            for (i = r - 1, j = c - 1; i >= 0 && j >= 0; --i, --j) {
                pressure[i][j] += 1;
            }
            for (i = r + 1, j = c - 1; i < n && j >= 0; ++i, --j) {
                pressure[i][j] += 1;
            }
            for (i = r - 1, j = c + 1; i >= 0 && j < n; --i, ++j) {
                pressure[i][j] += 1;
            }
            for (i = r + 1, j = c + 1; i < n && j < n; ++i, ++j) {
                pressure[i][j] += 1;
            }
        }
    }

    for (r = 0; r < n; ++r) {
        for (c = 0; c < n; ++c) {
            if (board[r][c] == 0 && pressure[r][c] == 0) {
                safe_empty_cells += 1;
            }
        }
    }

    return safe_empty_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_diagonal_pressure_map(int n, const int board[n][n], int pressure[n][n])
{
    int r, c, i, j;
    int safe_empty_cells = 0;

    for (r = 0; r < n; ++r) {
        int *prow = pressure[r];
        int remaining = n;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prow + offset), vzero, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    for (r = 0; r < n; ++r) {
        for (c = 0; c < n; ++c) {
            if (board[r][c] == 0) {
                continue;
            }

            for (i = r - 1, j = c - 1; i >= 0 && j >= 0; --i, --j) {
                pressure[i][j] += 1;
            }
            for (i = r + 1, j = c - 1; i < n && j >= 0; ++i, --j) {
                pressure[i][j] += 1;
            }
            for (i = r - 1, j = c + 1; i >= 0 && j < n; --i, ++j) {
                pressure[i][j] += 1;
            }
            for (i = r + 1, j = c + 1; i < n && j < n; ++i, ++j) {
                pressure[i][j] += 1;
            }
        }
    }

    for (r = 0; r < n; ++r) {
        const int *brow = board[r];
        const int *prow = pressure[r];

        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vacc = vzero;

        for (int off = 0; off < n; off += (int)vl) {
            int remaining = n - off;
            vbool32_t m_tail = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

            vint32m1_t vb = __riscv_vle32_v_i32m1_m(m_tail, (const int32_t *)(brow + off), vl);
            vint32m1_t vp = __riscv_vle32_v_i32m1_m(m_tail, (const int32_t *)(prow + off), vl);

            vbool32_t mb0 = __riscv_vmseq_vx_i32m1_b32(vb, 0, vl);
            vbool32_t mp0 = __riscv_vmseq_vx_i32m1_b32(vp, 0, vl);
            vbool32_t ms = __riscv_vmand_mm_b32(mb0, mp0, vl);
            ms = __riscv_vmand_mm_b32(ms, m_tail, vl);

            vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(vzero, 1, ms, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
        }

        vint32m1_t init = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, init, vl);
        int32_t row_sum = 0;
        __riscv_vse32_v_i32m1(&row_sum, red, 1);
        safe_empty_cells += (int)row_sum;
    }

    return safe_empty_cells;
}

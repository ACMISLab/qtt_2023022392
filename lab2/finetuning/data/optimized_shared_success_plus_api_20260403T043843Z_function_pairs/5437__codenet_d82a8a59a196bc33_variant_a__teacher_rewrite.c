/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5437
 * Dataset record id: teacher::codenet_d82a8a59a196bc33_variant_a::grounded_direct_v1
 * sample_id: codenet_d82a8a59a196bc33_variant_a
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
int count_blocked_positions_for_row(const int *board, int n, int row, int *blocked_cols) {
    int col;
    int blocked_total = 0;

    for (col = 0; col < n; ++col) {
        blocked_cols[col] = 0;
    }

    for (col = 0; col < n; ++col) {
        int blocked = 0;
        int r, c;

        for (r = row - 1; r >= 0; --r) {
            if (board[r * n + col] != 0) {
                blocked = 1;
                break;
            }
        }

        for (r = row - 1, c = col - 1; !blocked && r >= 0 && c >= 0; --r, --c) {
            if (board[r * n + c] != 0) {
                blocked = 1;
                break;
            }
        }

        for (r = row - 1, c = col + 1; !blocked && r >= 0 && c < n; --r, ++c) {
            if (board[r * n + c] != 0) {
                blocked = 1;
                break;
            }
        }

        blocked_cols[col] = blocked;
        blocked_total += blocked;
    }

    return blocked_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_blocked_positions_for_row(const int *board, int n, int row, int *blocked_cols)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(blocked_cols + i, vzero, vl);
        i += (int)vl;
    }

    for (int r = row - 1; r >= 0; --r) {
        const int *row_ptr = board + r * n;
        int d = row - r;

        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vblock = __riscv_vle32_v_i32m1(blocked_cols + i, vl);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr + i, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vmark = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vblock = __riscv_vor_vv_i32m1(vblock, vmark, vl);
            __riscv_vse32_v_i32m1(blocked_cols + i, vblock, vl);
            i += (int)vl;
        }

        if (d < n) {
            int len = n - d;

            i = 0;
            while (i < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
                vint32m1_t vblock = __riscv_vle32_v_i32m1(blocked_cols + d + i, vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr + i, vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vmark = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                vblock = __riscv_vor_vv_i32m1(vblock, vmark, vl);
                __riscv_vse32_v_i32m1(blocked_cols + d + i, vblock, vl);
                i += (int)vl;
            }

            i = 0;
            while (i < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
                vint32m1_t vblock = __riscv_vle32_v_i32m1(blocked_cols + i, vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr + d + i, vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vmark = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                vblock = __riscv_vor_vv_i32m1(vblock, vmark, vl);
                __riscv_vse32_v_i32m1(blocked_cols + i, vblock, vl);
                i += (int)vl;
            }
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero_full = __riscv_vmv_v_x_i32m1(0, vlmax);

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vblock = __riscv_vle32_v_i32m1(blocked_cols + i, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vblock, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmark = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);

        __riscv_vse32_v_i32m1(blocked_cols + i, vmark, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmark, vl);
        i += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero_full, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1035
 * Dataset record id: teacher::codenet_24c712caf57611aa_variant_b::grounded_direct_v1
 * sample_id: codenet_24c712caf57611aa_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int trace_peak_seam(int rows, int cols, const int acc[rows][cols], int out_r[], int out_c[], int out_cap) {
    if (rows <= 0 || cols <= 0 || out_cap <= 0) {
        return 0;
    }

    int best_col = 0;
    int scan = 1;
    while (scan < cols) {
        if (acc[rows - 1][scan] > acc[rows - 1][best_col]) {
            best_col = scan;
        }
        scan++;
    }

    int r = rows - 1;
    int len = 0;
    while (r >= 0 && len < out_cap) {
        out_r[len] = r;
        out_c[len] = best_col;
        len++;

        if (r == 0) {
            break;
        }

        int next_col = best_col;
        int best_val = acc[r - 1][best_col];

        if (best_col > 0 && acc[r - 1][best_col - 1] > best_val) {
            best_val = acc[r - 1][best_col - 1];
            next_col = best_col - 1;
        }
        if (best_col + 1 < cols && acc[r - 1][best_col + 1] > best_val) {
            best_val = acc[r - 1][best_col + 1];
            next_col = best_col + 1;
        }

        best_col = next_col;
        r--;
    }

    int i = 0;
    int j = len - 1;
    while (i < j) {
        int tr = out_r[i];
        out_r[i] = out_r[j];
        out_r[j] = tr;

        int tc = out_c[i];
        out_c[i] = out_c[j];
        out_c[j] = tc;

        i++;
        j--;
    }

    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trace_peak_seam(int rows, int cols, const int acc[rows][cols], int out_r[], int out_c[], int out_cap)
{
    if (rows <= 0 || cols <= 0 || out_cap <= 0) {
        return 0;
    }

    const int *last_row = acc[rows - 1];
    int best_col;
    {
        const size_t n = (size_t)cols;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        size_t i = 0;
        size_t vl = vlmax;

        vint32m1_t vmax = __riscv_vle32_v_i32m1((const int32_t *)last_row, vl);
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        i += vl;

        while (i < n) {
            vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(last_row + i), vl);
            vuint32m1_t idx =
                __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)i, vl);
            vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(v, vmax, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
            vidx = __riscv_vmerge_vvm_u32m1(vidx, idx, m, vl);
            i += vl;
        }

        vint32m1_t init = __riscv_vmv_v_x_i32m1(__riscv_vmv_x_s_i32m1_i32(vmax), vlmax);
        vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, init, vlmax);
        int32_t maxv = __riscv_vmv_x_s_i32m1_i32(red);

        vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vmax, maxv, vlmax);
        vuint32m1_t big = __riscv_vmv_v_x_u32m1(~(uint32_t)0, vlmax);
        vuint32m1_t idx_sel = __riscv_vmerge_vvm_u32m1(big, vidx, eq, vlmax);
        vuint32m1_t redi = __riscv_vredminu_vs_u32m1_u32m1(idx_sel, big, vlmax);
        best_col = (int)__riscv_vmv_x_s_u32m1_u32(redi);
    }

    int r = rows - 1;
    int len = 0;
    while (r >= 0 && len < out_cap) {
        out_r[len] = r;
        out_c[len] = best_col;
        len++;

        if (r == 0) {
            break;
        }

        int next_col = best_col;
        int row_above = r - 1;
        int local_best = acc[row_above][best_col];

        if (best_col > 0 && acc[row_above][best_col - 1] > local_best) {
            local_best = acc[row_above][best_col - 1];
            next_col = best_col - 1;
        }
        if (best_col + 1 < cols && acc[row_above][best_col + 1] > local_best) {
            next_col = best_col + 1;
        }

        best_col = next_col;
        r--;
    }

    int i = 0;
    int j = len - 1;
    while (i < j) {
        int tr = out_r[i];
        out_r[i] = out_r[j];
        out_r[j] = tr;

        int tc = out_c[i];
        out_c[i] = out_c[j];
        out_c[j] = tc;

        i++;
        j--;
    }

    return len;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5257
 * Dataset record id: teacher::codenet_d036b7803bb51ec8_variant_b::grounded_direct_v1
 * sample_id: codenet_d036b7803bb51ec8_variant_b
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
int find_matrix_peak_patch(const int *matrix, int rows, int cols, int *peak_row, int *peak_col)
{
    if (!matrix || !peak_row || !peak_col || rows < 3 || cols < 3)
        return -1;

    int low = 1;
    int high = rows - 2;

    while (low <= high)
    {
        int mid = low + (high - low) / 2;

        int c = 1;
        int best_col = 1;
        int best_band = matrix[(mid - 1) * cols + 1]
                      + matrix[mid * cols + 1]
                      + matrix[(mid + 1) * cols + 1];

        while (c <= cols - 2)
        {
            int band = matrix[(mid - 1) * cols + c]
                     + matrix[mid * cols + c]
                     + matrix[(mid + 1) * cols + c];
            if (band > best_band)
            {
                best_band = band;
                best_col = c;
            }
            c++;
        }

        int center_score = 0;
        int dr = -1;
        while (dr <= 1)
        {
            int dc = -1;
            while (dc <= 1)
            {
                center_score += matrix[(mid + dr) * cols + (best_col + dc)];
                dc++;
            }
            dr++;
        }

        int up_score = center_score - 1;
        if (mid > 1)
        {
            up_score = 0;
            dr = -1;
            while (dr <= 1)
            {
                int dc = -1;
                while (dc <= 1)
                {
                    up_score += matrix[(mid - 1 + dr) * cols + (best_col + dc)];
                    dc++;
                }
                dr++;
            }
        }

        int down_score = center_score - 1;
        if (mid < rows - 2)
        {
            down_score = 0;
            dr = -1;
            while (dr <= 1)
            {
                int dc = -1;
                while (dc <= 1)
                {
                    down_score += matrix[(mid + 1 + dr) * cols + (best_col + dc)];
                    dc++;
                }
                dr++;
            }
        }

        if (center_score >= up_score && center_score >= down_score)
        {
            *peak_row = mid;
            *peak_col = best_col;
            return mid * cols + best_col;
        }
        else if (down_score > center_score)
        {
            low = mid + 1;
        }
        else
        {
            high = mid - 1;
        }
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_matrix_peak_patch(const int *matrix, int rows, int cols, int *peak_row, int *peak_col)
{
    if (!matrix || !peak_row || !peak_col || rows < 3 || cols < 3)
        return -1;

    int low = 1;
    int high = rows - 2;

    while (low <= high)
    {
        int mid = low + (high - low) / 2;

        const int *row_up = matrix + (mid - 1) * cols;
        const int *row_mid = matrix + mid * cols;
        const int *row_down = matrix + (mid + 1) * cols;

        int col_limit = cols - 2;
        int c = 1;
        int ncol = col_limit;

        const int32_t vmin_sentinel = (int32_t)0x80000000u;
        size_t vl_acc = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(vmin_sentinel, vl_acc);
        vuint32m1_t vbest_idx = __riscv_vmv_v_x_u32m1(0xffffffffu, vl_acc);

        while (ncol > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)ncol);

            vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            vint32m1_t v_mid = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
            vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(row_down + c), vl);

            vint32m1_t v_band = __riscv_vadd_vv_i32m1(v_up, v_mid, vl);
            v_band = __riscv_vadd_vv_i32m1(v_band, v_down, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);

            vbool32_t m_upd = __riscv_vmslt_vv_i32m1_b32(vbest, v_band, vl);
            vbest = __riscv_vmerge_vvm_i32m1(vbest, v_band, m_upd, vl);
            vbest_idx = __riscv_vmerge_vvm_u32m1(vbest_idx, v_idx, m_upd, vl);

            c += (int)vl;
            ncol -= (int)vl;
        }

        __riscv_vsetvl_e32m1(vl_acc);
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(vmin_sentinel, vl_acc);
        vint32m1_t vmax_red = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vl_acc);
        int32_t best_band = vmin_sentinel;
        __riscv_vse32_v_i32m1(&best_band, vmax_red, 1);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vbest, best_band, vl_acc);
        vuint32m1_t vsent = __riscv_vmv_v_x_u32m1(0xffffffffu, vl_acc);
        vuint32m1_t idx_cand = __riscv_vmerge_vvm_u32m1(vsent, vbest_idx, meq, vl_acc);
        vuint32m1_t idx_red = __riscv_vredminu_vs_u32m1_u32m1(idx_cand, vsent, vl_acc);
        uint32_t best_col_u = 1;
        __riscv_vse32_v_u32m1(&best_col_u, idx_red, 1);
        int best_col = (int)best_col_u;

        int center_score = 0;
        int dr = -1;
        while (dr <= 1)
        {
            int dc = -1;
            while (dc <= 1)
            {
                center_score += matrix[(mid + dr) * cols + (best_col + dc)];
                dc++;
            }
            dr++;
        }

        int up_score = center_score - 1;
        if (mid > 1)
        {
            up_score = 0;
            dr = -1;
            while (dr <= 1)
            {
                int dc = -1;
                while (dc <= 1)
                {
                    up_score += matrix[(mid - 1 + dr) * cols + (best_col + dc)];
                    dc++;
                }
                dr++;
            }
        }

        int down_score = center_score - 1;
        if (mid < rows - 2)
        {
            down_score = 0;
            dr = -1;
            while (dr <= 1)
            {
                int dc = -1;
                while (dc <= 1)
                {
                    down_score += matrix[(mid + 1 + dr) * cols + (best_col + dc)];
                    dc++;
                }
                dr++;
            }
        }

        if (center_score >= up_score && center_score >= down_score)
        {
            *peak_row = mid;
            *peak_col = best_col;
            return mid * cols + best_col;
        }
        else if (down_score > center_score)
        {
            low = mid + 1;
        }
        else
        {
            high = mid - 1;
        }
    }

    return -1;
}

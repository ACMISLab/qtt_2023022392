/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5045
 * Dataset record id: teacher::codenet_c582d31e6476668d_variant_b::grounded_direct_v1
 * sample_id: codenet_c582d31e6476668d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int compute_space_neighborhood_score(const char *editor, int rows, int cols, int stride, int *row_score) {
    int r, c, dr, dc;
    int total = 0;

    if (!editor || !row_score || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int first_space = -1;
        const char *row_ptr = editor + r * stride;
        int local = 0;

        for (c = 0; c < cols; ++c) {
            if (row_ptr[c] == ' ') {
                first_space = c;
                break;
            }
        }

        if (first_space < 0) {
            row_score[r] = 0;
            continue;
        }

        for (dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (dc = -1; dc <= 1; ++dc) {
                int cc = first_space + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                if (editor[rr * stride + cc] == ' ') {
                    local -= 1;
                } else {
                    local += 1;
                }
            }
        }

        row_score[r] = local;
        total += local;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_space_neighborhood_score(const char *editor, int rows, int cols, int stride, int *row_score)
{
    if (!editor || !row_score || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    int total = 0;
    for (int r = 0; r < rows; ++r) {
        const unsigned char *row_ptr = (const unsigned char *)(const void *)(editor + (ptrdiff_t)r * stride);
        int first_space = -1;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
            vuint8m1_t v = __riscv_vle8_v_u8m1(row_ptr + c, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)' ', vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) {
                first_space = c + (int)idx;
                break;
            }

            c += (int)vl;
        }

        if (first_space < 0) {
            row_score[r] = 0;
            continue;
        }

        int local = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if ((unsigned)rr >= (unsigned)rows) {
                continue;
            }

            const unsigned char *nbr_row =
                (const unsigned char *)(const void *)(editor + (ptrdiff_t)rr * stride);
            int left = first_space - 1;
            if (left < 0) {
                left = 0;
            }
            int right = first_space + 1;
            if (right >= cols) {
                right = cols - 1;
            }

            for (int cc = left; cc <= right; ++cc) {
                local += (nbr_row[cc] == (unsigned char)' ') ? -1 : 1;
            }
        }

        row_score[r] = local;
        total += local;
    }

    return total;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4142
 * Dataset record id: teacher::codenet_9ef97455636d2fe9_variant_b::grounded_direct_v1
 * sample_id: codenet_9ef97455636d2fe9_variant_b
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
int count_corner_sum_matches(const int *matrix, int rows, int cols, int window, int target, int *match_map) {
    if (!matrix || !match_map || rows <= 0 || cols <= 0 || window <= 0) {
        return 0;
    }

    int total_matches = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int local_matches = 0;
            int a = matrix[r * cols + c];

            int span_row = rows - r;
            int span_col = cols - c;
            int span = span_row < span_col ? span_row : span_col;
            if (span > window) {
                span = window;
            }

            for (int b = 0; b < span; ++b) {
                const int *row_ptr = matrix + (r + b) * cols;
                for (int d = 0; d < span; ++d) {
                    int down = row_ptr[c];
                    int right = matrix[r * cols + (c + d)];
                    int diag = row_ptr[c + d];
                    if (a + down + right + diag == target) {
                        ++local_matches;
                    }
                }
            }

            match_map[r * cols + c] = local_matches;
            total_matches += local_matches;
        }
    }

    return total_matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_corner_sum_matches(const int *matrix, int rows, int cols, int window, int target, int *match_map)
{
    if (!matrix || !match_map || rows <= 0 || cols <= 0 || window <= 0) {
        return 0;
    }

    int total_matches = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        const int *row_r = matrix + (ptrdiff_t)r * cols;
        for (int c = 0; c < cols; ++c) {
            const int a = row_r[c];

            int span_row = rows - r;
            int span_col = cols - c;
            int span = span_row < span_col ? span_row : span_col;
            if (span > window) {
                span = window;
            }

            vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

            const int *right_row = row_r + c;

            for (int b = 0; b < span; ++b) {
                const int *row_ptr = matrix + (ptrdiff_t)(r + b) * cols;
                const int down = row_ptr[c];
                const int bias = a + down;

                const int *diag_row = row_ptr + c;

                for (int d = 0; d < span; d += (int)vlmax) {
                    int remaining = span - d;
                    uint32_t rem = (remaining < (int)vlmax) ? (uint32_t)remaining : (uint32_t)vlmax;
                    vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

                    const int32_t *right_base = (const int32_t *)(right_row + d);
                    const int32_t *diag_base = (const int32_t *)(diag_row + d);

                    vint32m1_t vright = __riscv_vle32_v_i32m1_m(m_valid, right_base, vlmax);
                    vint32m1_t vdiag = __riscv_vle32_v_i32m1_m(m_valid, diag_base, vlmax);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vright, vdiag, vlmax);
                    vsum = __riscv_vadd_vx_i32m1(vsum, bias, vlmax);

                    vbool32_t m_match = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
                    m_match = __riscv_vmand_mm_b32(m_match, m_valid, vlmax);

                    vcount = __riscv_vadd_vx_i32m1_m(m_match, vcount, 1, vlmax);
                }
            }

            const int local_matches =
                __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax));

            match_map[(ptrdiff_t)r * cols + c] = local_matches;
            total_matches += local_matches;
        }
    }

    return total_matches;
}

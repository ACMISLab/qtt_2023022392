/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1211
 * Dataset record id: teacher::codenet_2b0f89e0d36604f7_variant_b::grounded_direct_v1
 * sample_id: codenet_2b0f89e0d36604f7_variant_b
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
int score_matrix_neighbors(const int *matrix, int rows, int cols, int *score_map) {
    if (matrix == 0 || score_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int hot_cells = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center = matrix[r * cols + c];
            int limit = center < 9 ? center : 9;
            int count = 0;

            for (int i = 0; i <= limit; ++i) {
                int rr = r + (i / 4) - 1;
                int cc = c + (i % 4) - 1;

                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    int diff = center - matrix[rr * cols + cc];
                    if (diff >= 0 && diff < 10) {
                        ++count;
                    }
                }
            }

            score_map[r * cols + c] = count;
            if (count >= 4) {
                ++hot_cells;
            }
        }
    }

    return hot_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_matrix_neighbors(const int *matrix, int rows, int cols, int *score_map)
{
    if (matrix == 0 || score_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    size_t total_elems = (size_t)rows * (size_t)cols;
    uintptr_t matrix_begin = (uintptr_t)(const void *)matrix;
    uintptr_t matrix_end = matrix_begin + total_elems * sizeof(int);
    uintptr_t score_begin = (uintptr_t)(void *)score_map;
    uintptr_t score_end = score_begin + total_elems * sizeof(int);
    int no_overlap = (score_end <= matrix_begin) || (matrix_end <= score_begin);
    int use_vector = no_overlap && rows >= 3 && cols >= 4;

    int hot_boundary = 0;
    vint64m2_t hot_acc = __riscv_vmv_v_x_i64m2(0, 1);
    size_t vlmax = 0;
    vuint32m1_t vid = __riscv_vmv_v_x_u32m1(0, 1);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, 1);

    if (use_vector) {
        vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vid = __riscv_vid_v_u32m1(vlmax);
        vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        hot_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    }

    for (int r = 0; r < rows; ++r) {
        if (!use_vector || r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int center = matrix[r * cols + c];
                int limit = center < 9 ? center : 9;
                int count = 0;

                for (int i = 0; i <= limit; ++i) {
                    int rr = r + (i / 4) - 1;
                    int cc = c + (i % 4) - 1;
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int diff = center - matrix[rr * cols + cc];
                        if (diff >= 0 && diff < 10) {
                            ++count;
                        }
                    }
                }

                score_map[r * cols + c] = count;
                if (count >= 4) {
                    ++hot_boundary;
                }
            }
            continue;
        }

        int center0 = matrix[r * cols + 0];
        {
            int limit = center0 < 9 ? center0 : 9;
            int count = 0;
            for (int i = 0; i <= limit; ++i) {
                int rr = r + (i / 4) - 1;
                int cc = 0 + (i % 4) - 1;
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    int diff = center0 - matrix[rr * cols + cc];
                    if (diff >= 0 && diff < 10) {
                        ++count;
                    }
                }
            }
            score_map[r * cols + 0] = count;
            if (count >= 4) {
                ++hot_boundary;
            }
        }

        int last_vec = cols - 3;
        int c = 1;
        while (c <= last_vec) {
            size_t remaining = (size_t)(last_vec - c + 1);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            const int *center_ptr = matrix + r * cols + c;
            vint32m1_t vcenter = __riscv_vle32_v_i32m1_m(m, (const int32_t *)center_ptr, vlmax);
            vcenter = __riscv_vmerge_vvm_i32m1(vzero32, vcenter, m, vlmax);

            vint32m1_t vcount = vzero32;

            for (int i = 0; i <= 9; ++i) {
                int dr = (i / 4) - 1;
                int dc = (i % 4) - 1;
                const int *neigh_ptr = matrix + (r + dr) * cols + (c + dc);

                vbool32_t m_i = __riscv_vmsge_vx_i32m1_b32(vcenter, i, vlmax);
                m_i = __riscv_vmand_mm_b32(m_i, m, vlmax);

                vint32m1_t vneigh = __riscv_vle32_v_i32m1_m(m_i, (const int32_t *)neigh_ptr, vlmax);
                vneigh = __riscv_vmerge_vvm_i32m1(vzero32, vneigh, m_i, vlmax);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcenter, vneigh, vlmax);
                vbool32_t m_nonneg = __riscv_vmsge_vx_i32m1_b32(vdiff, 0, vlmax);
                vbool32_t m_lt10 = __riscv_vmslt_vx_i32m1_b32(vdiff, 10, vlmax);
                vbool32_t m_diff = __riscv_vmand_mm_b32(m_nonneg, m_lt10, vlmax);
                vbool32_t m_inc = __riscv_vmand_mm_b32(m_i, m_diff, vlmax);

                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_inc, vlmax);
                vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vlmax);
            }

            int32_t *score_ptr = (int32_t *)(score_map + r * cols + c);
            __riscv_vse32_v_i32m1_m(m, score_ptr, vcount, vlmax);

            vbool32_t m_hot = __riscv_vmsge_vx_i32m1_b32(vcount, 4, vlmax);
            m_hot = __riscv_vmand_mm_b32(m_hot, m, vlmax);
            vint32m1_t vhot = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_hot, vlmax);
            vint64m2_t vhot64 = __riscv_vwadd_vx_i64m2(vhot, 0, vlmax);
            hot_acc = __riscv_vadd_vv_i64m2(hot_acc, vhot64, vlmax);

            c += (int)vlmax;
        }

        for (int c_tail = cols - 2; c_tail < cols; ++c_tail) {
            int center = matrix[r * cols + c_tail];
            int limit = center < 9 ? center : 9;
            int count = 0;

            for (int i = 0; i <= limit; ++i) {
                int rr = r + (i / 4) - 1;
                int cc = c_tail + (i % 4) - 1;
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    int diff = center - matrix[rr * cols + cc];
                    if (diff >= 0 && diff < 10) {
                        ++count;
                    }
                }
            }

            score_map[r * cols + c_tail] = count;
            if (count >= 4) {
                ++hot_boundary;
            }
        }
    }

    if (!use_vector) {
        return hot_boundary;
    }

    vint64m1_t z64 = __riscv_vmv_v_x_i64m1((int64_t)0, (size_t)1);
    vint64m1_t sum_v = __riscv_vredsum_vs_i64m2_i64m1(hot_acc, z64, vlmax);
    int64_t hot_inside = __riscv_vmv_x_s_i64m1_i64(sum_v);
    return (int)(hot_boundary + (int)hot_inside);
}

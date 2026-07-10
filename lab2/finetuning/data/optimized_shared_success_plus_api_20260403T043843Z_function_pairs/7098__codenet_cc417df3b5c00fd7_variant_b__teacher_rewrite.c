/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7098
 * Dataset record id: teacher::codenet_cc417df3b5c00fd7_variant_b::grounded_direct_v1
 * sample_id: codenet_cc417df3b5c00fd7_variant_b
 * split: val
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
int accumulate_block_neighborhood_deficit(const int *grid,
                                          int rows,
                                          int cols,
                                          const int *row_limits,
                                          const int *col_limits,
                                          int block_h,
                                          int block_w,
                                          int *cell_scores) {
    if (!grid || !row_limits || !col_limits || !cell_scores || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    int total = 0;

    for (int bi = 0; bi < rows; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int row_base = i * cols;

                for (int j = bj; j < j_end; ++j) {
                    int idx = row_base + j;
                    int v = grid[idx];

                    int row_gap = row_limits[i] - v;
                    int col_gap = col_limits[j] - v;
                    int base = row_gap < col_gap ? row_gap : col_gap;
                    if (base < 0) {
                        base = 0;
                    }

                    int sum = base;
                    int count = 1;

                    if (i > 0) {
                        int up_v = grid[idx - cols];
                        int up_gap = row_limits[i - 1] - up_v;
                        if (up_gap > 0) {
                            sum += up_gap;
                            ++count;
                        }
                    }
                    if (i + 1 < rows) {
                        int down_v = grid[idx + cols];
                        int down_gap = row_limits[i + 1] - down_v;
                        if (down_gap > 0) {
                            sum += down_gap;
                            ++count;
                        }
                    }
                    if (j > 0) {
                        int left_v = grid[idx - 1];
                        int left_gap = col_limits[j - 1] - left_v;
                        if (left_gap > 0) {
                            sum += left_gap;
                            ++count;
                        }
                    }
                    if (j + 1 < cols) {
                        int right_v = grid[idx + 1];
                        int right_gap = col_limits[j + 1] - right_v;
                        if (right_gap > 0) {
                            sum += right_gap;
                            ++count;
                        }
                    }

                    int score = sum / count;
                    cell_scores[idx] = score;
                    total += score;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_block_neighborhood_deficit(const int *grid, int rows, int cols, const int *row_limits, const int *col_limits, int block_h, int block_w, int *cell_scores)
{
    if (!grid || !row_limits || !col_limits || !cell_scores || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    int total = 0;

    for (int bi = 0; bi < rows; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int row_base = i * cols;
                int interior_row = (i > 0 && i + 1 < rows);

                int vec_start = bj;
                int vec_end = bj;
                if (interior_row && cols > 2) {
                    vec_start = bj < 1 ? 1 : bj;
                    vec_end = j_end > (cols - 1) ? (cols - 1) : j_end;
                    if (vec_end < vec_start) {
                        vec_end = vec_start;
                    }
                }

                for (int j = bj; j < vec_start; ++j) {
                    int idx = row_base + j;
                    int v = grid[idx];

                    int row_gap = row_limits[i] - v;
                    int col_gap = col_limits[j] - v;
                    int base = row_gap < col_gap ? row_gap : col_gap;
                    if (base < 0) {
                        base = 0;
                    }

                    int sum = base;
                    int count = 1;

                    if (i > 0) {
                        int up_v = grid[idx - cols];
                        int up_gap = row_limits[i - 1] - up_v;
                        if (up_gap > 0) {
                            sum += up_gap;
                            ++count;
                        }
                    }
                    if (i + 1 < rows) {
                        int down_v = grid[idx + cols];
                        int down_gap = row_limits[i + 1] - down_v;
                        if (down_gap > 0) {
                            sum += down_gap;
                            ++count;
                        }
                    }
                    if (j > 0) {
                        int left_v = grid[idx - 1];
                        int left_gap = col_limits[j - 1] - left_v;
                        if (left_gap > 0) {
                            sum += left_gap;
                            ++count;
                        }
                    }
                    if (j + 1 < cols) {
                        int right_v = grid[idx + 1];
                        int right_gap = col_limits[j + 1] - right_v;
                        if (right_gap > 0) {
                            sum += right_gap;
                            ++count;
                        }
                    }

                    int score = sum / count;
                    cell_scores[idx] = score;
                    total += score;
                }

                if (vec_start < vec_end) {
                    int j = vec_start;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - vec_start));

                    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

                    const int row_lim_i = row_limits[i];
                    const int row_lim_up = row_limits[i - 1];
                    const int row_lim_dn = row_limits[i + 1];

                    vint32m1_t vrow_lim_i = __riscv_vmv_v_x_i32m1(row_lim_i, vl);
                    vint32m1_t vrow_lim_up = __riscv_vmv_v_x_i32m1(row_lim_up, vl);
                    vint32m1_t vrow_lim_dn = __riscv_vmv_v_x_i32m1(row_lim_dn, vl);

                    for (; j + (int)vl <= vec_end; j += (int)vl) {
                        int idx0 = row_base + j;

                        vint32m1_t vcenter = __riscv_vle32_v_i32m1(grid + idx0, vl);
                        vint32m1_t vcol_lim = __riscv_vle32_v_i32m1(col_limits + j, vl);

                        vint32m1_t vrow_gap = __riscv_vsub_vv_i32m1(vrow_lim_i, vcenter, vl);
                        vint32m1_t vcol_gap = __riscv_vsub_vv_i32m1(vcol_lim, vcenter, vl);
                        vint32m1_t vbase = __riscv_vmin_vv_i32m1(vrow_gap, vcol_gap, vl);
                        vbase = __riscv_vmax_vx_i32m1(vbase, 0, vl);

                        vint32m1_t vsum = vbase;
                        vint32m1_t vcount = vone;

                        vint32m1_t vup = __riscv_vle32_v_i32m1(grid + idx0 - cols, vl);
                        vint32m1_t vup_gap = __riscv_vsub_vv_i32m1(vrow_lim_up, vup, vl);
                        vint32m1_t vup_pos = __riscv_vmax_vx_i32m1(vup_gap, 0, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup_pos, vl);
                        vbool32_t m_up = __riscv_vmsgt_vx_i32m1_b32(vup_gap, 0, vl);
                        vint32m1_t vup_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_up, vl);
                        vcount = __riscv_vadd_vv_i32m1(vcount, vup_inc, vl);

                        vint32m1_t vdn = __riscv_vle32_v_i32m1(grid + idx0 + cols, vl);
                        vint32m1_t vdn_gap = __riscv_vsub_vv_i32m1(vrow_lim_dn, vdn, vl);
                        vint32m1_t vdn_pos = __riscv_vmax_vx_i32m1(vdn_gap, 0, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdn_pos, vl);
                        vbool32_t m_dn = __riscv_vmsgt_vx_i32m1_b32(vdn_gap, 0, vl);
                        vint32m1_t vdn_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_dn, vl);
                        vcount = __riscv_vadd_vv_i32m1(vcount, vdn_inc, vl);

                        vint32m1_t vleft = __riscv_vle32_v_i32m1(grid + idx0 - 1, vl);
                        vint32m1_t vleft_lim = __riscv_vle32_v_i32m1(col_limits + j - 1, vl);
                        vint32m1_t vleft_gap = __riscv_vsub_vv_i32m1(vleft_lim, vleft, vl);
                        vint32m1_t vleft_pos = __riscv_vmax_vx_i32m1(vleft_gap, 0, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft_pos, vl);
                        vbool32_t m_lt = __riscv_vmsgt_vx_i32m1_b32(vleft_gap, 0, vl);
                        vint32m1_t vlt_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_lt, vl);
                        vcount = __riscv_vadd_vv_i32m1(vcount, vlt_inc, vl);

                        vint32m1_t vright = __riscv_vle32_v_i32m1(grid + idx0 + 1, vl);
                        vint32m1_t vright_lim = __riscv_vle32_v_i32m1(col_limits + j + 1, vl);
                        vint32m1_t vright_gap = __riscv_vsub_vv_i32m1(vright_lim, vright, vl);
                        vint32m1_t vright_pos = __riscv_vmax_vx_i32m1(vright_gap, 0, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright_pos, vl);
                        vbool32_t m_rt = __riscv_vmsgt_vx_i32m1_b32(vright_gap, 0, vl);
                        vint32m1_t vrt_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_rt, vl);
                        vcount = __riscv_vadd_vv_i32m1(vcount, vrt_inc, vl);

                        vint32m1_t vscore = __riscv_vdiv_vv_i32m1(vsum, vcount, vl);
                        __riscv_vse32_v_i32m1(cell_scores + idx0, vscore, vl);
                        vtotal = __riscv_vadd_vv_i32m1(vtotal, vscore, vl);
                    }

                    vint32m1_t vtot_red = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vl);
                    int sum_buf[1];
                    __riscv_vse32_v_i32m1(sum_buf, vtot_red, 1);
                    total += sum_buf[0];

                    for (; j < vec_end; ++j) {
                        int idx = row_base + j;
                        int v = grid[idx];

                        int row_gap = row_limits[i] - v;
                        int col_gap = col_limits[j] - v;
                        int base = row_gap < col_gap ? row_gap : col_gap;
                        if (base < 0) {
                            base = 0;
                        }

                        int sum = base;
                        int count = 1;

                        int up_v = grid[idx - cols];
                        int up_gap = row_limits[i - 1] - up_v;
                        if (up_gap > 0) {
                            sum += up_gap;
                            ++count;
                        }

                        int down_v = grid[idx + cols];
                        int down_gap = row_limits[i + 1] - down_v;
                        if (down_gap > 0) {
                            sum += down_gap;
                            ++count;
                        }

                        int left_v = grid[idx - 1];
                        int left_gap = col_limits[j - 1] - left_v;
                        if (left_gap > 0) {
                            sum += left_gap;
                            ++count;
                        }

                        int right_v = grid[idx + 1];
                        int right_gap = col_limits[j + 1] - right_v;
                        if (right_gap > 0) {
                            sum += right_gap;
                            ++count;
                        }

                        int score = sum / count;
                        cell_scores[idx] = score;
                        total += score;
                    }
                }

                for (int j = vec_end; j < j_end; ++j) {
                    int idx = row_base + j;
                    int v = grid[idx];

                    int row_gap = row_limits[i] - v;
                    int col_gap = col_limits[j] - v;
                    int base = row_gap < col_gap ? row_gap : col_gap;
                    if (base < 0) {
                        base = 0;
                    }

                    int sum = base;
                    int count = 1;

                    if (i > 0) {
                        int up_v = grid[idx - cols];
                        int up_gap = row_limits[i - 1] - up_v;
                        if (up_gap > 0) {
                            sum += up_gap;
                            ++count;
                        }
                    }
                    if (i + 1 < rows) {
                        int down_v = grid[idx + cols];
                        int down_gap = row_limits[i + 1] - down_v;
                        if (down_gap > 0) {
                            sum += down_gap;
                            ++count;
                        }
                    }
                    if (j > 0) {
                        int left_v = grid[idx - 1];
                        int left_gap = col_limits[j - 1] - left_v;
                        if (left_gap > 0) {
                            sum += left_gap;
                            ++count;
                        }
                    }
                    if (j + 1 < cols) {
                        int right_v = grid[idx + 1];
                        int right_gap = col_limits[j + 1] - right_v;
                        if (right_gap > 0) {
                            sum += right_gap;
                            ++count;
                        }
                    }

                    int score = sum / count;
                    cell_scores[idx] = score;
                    total += score;
                }
            }
        }
    }

    return total;
}

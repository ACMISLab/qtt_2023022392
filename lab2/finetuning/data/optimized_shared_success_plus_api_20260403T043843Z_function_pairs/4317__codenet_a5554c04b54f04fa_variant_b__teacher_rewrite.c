/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4317
 * Dataset record id: teacher::codenet_a5554c04b54f04fa_variant_b::grounded_direct_v1
 * sample_id: codenet_a5554c04b54f04fa_variant_b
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
int tiled_neighborhood_accumulate(const int *matrix, int rows, int cols,
                                  int tile_h, int tile_w,
                                  int low, int high,
                                  int *scores) {
    if (!matrix || !scores || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (tile_h <= 0) {
        tile_h = 1;
    }
    if (tile_w <= 0) {
        tile_w = 1;
    }

    int in_range = 0;
    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    int start = matrix[idx];
                    if (start < 0) {
                        start = 0;
                    }
                    if (start > 9) {
                        start = 9;
                    }

                    int sum = 0;
                    for (int k = start; k <= 9; ++k) {
                        int rr = r + (k % 3) - 1;
                        int cc = c + ((k / 3) % 3) - 1;
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += matrix[rr * cols + cc];
                        }
                    }

                    scores[idx] = sum;
                    if (low <= sum && sum <= high) {
                        ++in_range;
                    }
                }
            }
        }
    }

    return in_range;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighborhood_accumulate(const int *matrix, int rows, int cols, int tile_h, int tile_w, int low, int high, int *scores)
{
    if (!matrix || !scores || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (tile_h <= 0) {
        tile_h = 1;
    }
    if (tile_w <= 0) {
        tile_w = 1;
    }

    int in_range = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                if (r > 0 && r < rows - 1) {
                    int mid_start = bc < 1 ? 1 : bc;
                    int mid_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (int c = bc; c < mid_start; ++c) {
                        int idx = r * cols + c;
                        int start = matrix[idx];
                        if (start < 0) start = 0;
                        if (start > 9) start = 9;

                        int sum = 0;
                        for (int k = start; k <= 9; ++k) {
                            int rr = r + (k % 3) - 1;
                            int cc = c + ((k / 3) % 3) - 1;
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                sum += matrix[rr * cols + cc];
                            }
                        }

                        scores[idx] = sum;
                        if (low <= sum && sum <= high) {
                            ++in_range;
                        }
                    }

                    int c = mid_start;
                    const int row_above = (r - 1) * cols;
                    const int row_cur = r * cols;
                    const int row_below = (r + 1) * cols;

                    while (c < mid_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));

                        vint32m1_t vstart = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_cur + c), vl);
                        vstart = __riscv_vmax_vx_i32m1(vstart, 0, vl);
                        vstart = __riscv_vmin_vx_i32m1(vstart, 9, vl);

                        vint32m1_t vtl = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_above + c - 1), vl);
                        vint32m1_t vtm = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_above + c), vl);
                        vint32m1_t vtr = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_above + c + 1), vl);

                        vint32m1_t vml = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_cur + c - 1), vl);
                        vint32m1_t vmc = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_cur + c), vl);
                        vint32m1_t vmr = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_cur + c + 1), vl);

                        vint32m1_t vbl = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_below + c - 1), vl);
                        vint32m1_t vbm = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_below + c), vl);
                        vint32m1_t vbr = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_below + c + 1), vl);

                        vint32m1_t vsum = __riscv_vmul_vx_i32m1(vtl, 2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vtm, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vtr, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vml, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vmc, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vmr, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vbl, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vbm, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vbr, vl);

                        vbool32_t m;
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 1, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vtl, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 2, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vtm, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 3, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vtr, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 4, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vml, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 5, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vmc, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 6, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vmr, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 7, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vbl, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 8, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vbm, vl);
                        m = __riscv_vmsge_vx_i32m1_b32(vstart, 9, vl);
                        vsum = __riscv_vsub_vv_i32m1_m(m, vsum, vbr, vl);

                        __riscv_vse32_v_i32m1((int32_t *)(scores + row_cur + c), vsum, vl);

                        vbool32_t m_ge_low = __riscv_vmsge_vx_i32m1_b32(vsum, low, vl);
                        vbool32_t m_le_high = __riscv_vmsle_vx_i32m1_b32(vsum, high, vl);
                        vbool32_t m_in = __riscv_vmand_mm_b32(m_ge_low, m_le_high, vl);
                        vcnt = __riscv_vadd_vv_i32m1_m(m_in, vcnt, vone, vl);

                        c += (int)vl;
                    }

                    for (int cc = mid_end; cc < c_end; ++cc) {
                        int idx = r * cols + cc;
                        int start = matrix[idx];
                        if (start < 0) start = 0;
                        if (start > 9) start = 9;

                        int sum = 0;
                        for (int k = start; k <= 9; ++k) {
                            int rr = r + (k % 3) - 1;
                            int c2 = cc + ((k / 3) % 3) - 1;
                            if (rr >= 0 && rr < rows && c2 >= 0 && c2 < cols) {
                                sum += matrix[rr * cols + c2];
                            }
                        }

                        scores[idx] = sum;
                        if (low <= sum && sum <= high) {
                            ++in_range;
                        }
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        int idx = r * cols + c;
                        int start = matrix[idx];
                        if (start < 0) start = 0;
                        if (start > 9) start = 9;

                        int sum = 0;
                        for (int k = start; k <= 9; ++k) {
                            int rr = r + (k % 3) - 1;
                            int cc = c + ((k / 3) % 3) - 1;
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                sum += matrix[rr * cols + cc];
                            }
                        }

                        scores[idx] = sum;
                        if (low <= sum && sum <= high) {
                            ++in_range;
                        }
                    }
                }
            }
        }
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    int32_t add = 0;
    __riscv_vse32_v_i32m1(&add, red, 1);
    in_range += (int)add;

    return in_range;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0416
 * Dataset record id: teacher::codenet_093722f446a1f424_variant_b::grounded_direct_v1
 * sample_id: codenet_093722f446a1f424_variant_b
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
int matrix_tile_deficit_score(const int *grid, int rows, int cols, int stride, int *row_max, int *col_max)
{
    if (grid == 0 || row_max == 0 || col_max == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        row_max[i] = grid[i * stride];
    }
    for (int j = 0; j < cols; ++j) {
        col_max[j] = grid[j];
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;
        for (int j = 0; j < cols; ++j) {
            int v = grid[base + j];
            if (v > row_max[i]) {
                row_max[i] = v;
            }
            if (v > col_max[j]) {
                col_max[j] = v;
            }
        }
    }

    long long score = 0;
    int block = 4;

    for (int bi = 0; bi < rows; bi += block) {
        int i_end = bi + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int j_end = bj + block;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int base = i * stride;
                for (int j = bj; j < j_end; ++j) {
                    int idx = base + j;
                    int cell = grid[idx];
                    int cap = row_max[i] < col_max[j] ? row_max[i] : col_max[j];

                    if (cap > cell) {
                        int nsum = cell;
                        int ncnt = 1;

                        if (i > 0) {
                            nsum += grid[idx - stride];
                            ++ncnt;
                        }
                        if (i + 1 < rows) {
                            nsum += grid[idx + stride];
                            ++ncnt;
                        }
                        if (j > 0) {
                            nsum += grid[idx - 1];
                            ++ncnt;
                        }
                        if (j + 1 < cols) {
                            nsum += grid[idx + 1];
                            ++ncnt;
                        }

                        int navg = nsum / ncnt;
                        int smooth_gap = cap - navg;
                        if (smooth_gap < 0) {
                            smooth_gap = 0;
                        }

                        score += (long long)(cap - cell) + smooth_gap;
                    }
                }
            }
        }
    }

    if (score > 2147483647LL) {
        return 2147483647;
    }
    return (int)score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_tile_deficit_score(const int *grid, int rows, int cols, int stride, int *row_max, int *col_max)
{
    if (grid == 0 || row_max == 0 || col_max == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    {
        ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        int r = 0;
        while (r < rows) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
            const int32_t *base = (const int32_t *)(grid + (ptrdiff_t)r * stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row_max + r), v, vl);
            r += (int)vl;
        }
    }

    {
        int c = 0;
        const int32_t *src = (const int32_t *)grid;
        int32_t *dst = (int32_t *)col_max;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + c, vl);
            __riscv_vse32_v_i32m1(dst + c, v, vl);
            c += (int)vl;
        }
    }

    size_t vlmax_cols = __riscv_vsetvl_e32m1((size_t)cols);
    for (int r = 0; r < rows; ++r) {
        const int32_t *row_ptr = (const int32_t *)(grid + (ptrdiff_t)r * stride);
        int rmax0 = row_max[r];
        vint32m1_t vmax_row = __riscv_vmv_v_x_i32m1(rmax0, vlmax_cols);

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vmax_row = __riscv_vmax_vv_i32m1(vmax_row, v, vl);

            vint32m1_t cm = __riscv_vle32_v_i32m1((const int32_t *)(col_max + c), vl);
            cm = __riscv_vmax_vv_i32m1(cm, v, vl);
            __riscv_vse32_v_i32m1((int32_t *)(col_max + c), cm, vl);

            c += (int)vl;
        }

        vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax_row, __riscv_vmv_v_x_i32m1(rmax0, vlmax_cols), vlmax_cols);
        row_max[r] = __riscv_vmv_x_s_i32m1_i32(red);
    }

    long long score = 0;

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            int base = r * stride;
            for (int c = 0; c < cols; ++c) {
                int idx = base + c;
                int cell = grid[idx];
                int cap = row_max[r] < col_max[c] ? row_max[r] : col_max[c];

                if (cap > cell) {
                    int nsum = cell;
                    int ncnt = 1;
                    if (r > 0) {
                        nsum += grid[idx - stride];
                        ++ncnt;
                    }
                    if (r + 1 < rows) {
                        nsum += grid[idx + stride];
                        ++ncnt;
                    }
                    if (c > 0) {
                        nsum += grid[idx - 1];
                        ++ncnt;
                    }
                    if (c + 1 < cols) {
                        nsum += grid[idx + 1];
                        ++ncnt;
                    }

                    int navg = nsum / ncnt;
                    int smooth_gap = cap - navg;
                    if (smooth_gap < 0) {
                        smooth_gap = 0;
                    }

                    score += (long long)(cap - cell) + (long long)smooth_gap;
                }
            }
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            int idx = c;
            int cell = grid[idx];
            int cap = row_max[0] < col_max[c] ? row_max[0] : col_max[c];

            if (cap > cell) {
                int nsum = cell;
                int ncnt = 1;
                nsum += grid[idx + stride];
                ++ncnt;
                if (c > 0) {
                    nsum += grid[idx - 1];
                    ++ncnt;
                }
                if (c + 1 < cols) {
                    nsum += grid[idx + 1];
                    ++ncnt;
                }

                int navg = nsum / ncnt;
                int smooth_gap = cap - navg;
                if (smooth_gap < 0) {
                    smooth_gap = 0;
                }
                score += (long long)(cap - cell) + (long long)smooth_gap;
            }
        }

        int last_r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int idx = last_r * stride + c;
            int cell = grid[idx];
            int cap = row_max[last_r] < col_max[c] ? row_max[last_r] : col_max[c];

            if (cap > cell) {
                int nsum = cell;
                int ncnt = 1;
                nsum += grid[idx - stride];
                ++ncnt;
                if (c > 0) {
                    nsum += grid[idx - 1];
                    ++ncnt;
                }
                if (c + 1 < cols) {
                    nsum += grid[idx + 1];
                    ++ncnt;
                }

                int navg = nsum / ncnt;
                int smooth_gap = cap - navg;
                if (smooth_gap < 0) {
                    smooth_gap = 0;
                }
                score += (long long)(cap - cell) + (long long)smooth_gap;
            }
        }

        for (int r = 1; r + 1 < rows; ++r) {
            int base = r * stride;
            int cap_row = row_max[r];

            {
                int idx = base;
                int cell = grid[idx];
                int cap = cap_row < col_max[0] ? cap_row : col_max[0];
                if (cap > cell) {
                    int nsum = cell;
                    int ncnt = 1;
                    nsum += grid[idx - stride];
                    ++ncnt;
                    nsum += grid[idx + stride];
                    ++ncnt;
                    if (cols > 1) {
                        nsum += grid[idx + 1];
                        ++ncnt;
                    }
                    int navg = nsum / ncnt;
                    int smooth_gap = cap - navg;
                    if (smooth_gap < 0) smooth_gap = 0;
                    score += (long long)(cap - cell) + (long long)smooth_gap;
                }
            }

            {
                int c = cols - 1;
                int idx = base + c;
                int cell = grid[idx];
                int cap = cap_row < col_max[c] ? cap_row : col_max[c];
                if (cap > cell) {
                    int nsum = cell;
                    int ncnt = 1;
                    nsum += grid[idx - stride];
                    ++ncnt;
                    nsum += grid[idx + stride];
                    ++ncnt;
                    if (cols > 1) {
                        nsum += grid[idx - 1];
                        ++ncnt;
                    }
                    int navg = nsum / ncnt;
                    int smooth_gap = cap - navg;
                    if (smooth_gap < 0) smooth_gap = 0;
                    score += (long long)(cap - cell) + (long long)smooth_gap;
                }
            }

            const int32_t *row0 = (const int32_t *)(grid + base);
            const int32_t *rowm1 = (const int32_t *)(grid + base - stride);
            const int32_t *rowp1 = (const int32_t *)(grid + base + stride);

            int c = 1;
            int interior_end = cols - 1;
            while (c < interior_end) {
                int remaining = interior_end - c;
                size_t vl64 = __riscv_vsetvl_e64m1((size_t)remaining);
                __riscv_vsetvl_e32m1(vl64);
                size_t vl = vl64;

                vint32m1_t vcell = __riscv_vle32_v_i32m1(row0 + c, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(rowm1 + c, vl);
                vint32m1_t vdn = __riscv_vle32_v_i32m1(rowp1 + c, vl);
                vint32m1_t vlft = __riscv_vle32_v_i32m1(row0 + c - 1, vl);
                vint32m1_t vrt = __riscv_vle32_v_i32m1(row0 + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcell, vup, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdn, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vlft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrt, vl);

                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, 5, vl);

                vint32m1_t vcap = __riscv_vmv_v_x_i32m1(cap_row, vl);
                vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)(col_max + c), vl);
                vcap = __riscv_vmin_vv_i32m1(vcap, vcol, vl);

                vbool32_t m_cap = __riscv_vmsgt_vv_i32m1_b32(vcap, vcell, vl);

                vint32m1_t vgap = __riscv_vsub_vv_i32m1(vcap, vcell, vl);
                vint32m1_t vsmooth = __riscv_vsub_vv_i32m1(vcap, vavg, vl);
                vsmooth = __riscv_vmax_vx_i32m1(vsmooth, 0, vl);

                vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
                vcontrib = __riscv_vadd_vv_i32m1_m(m_cap, vcontrib, vgap, vl);
                vcontrib = __riscv_vadd_vv_i32m1_m(m_cap, vcontrib, vsmooth, vl);

                __riscv_vsetvl_e64m1(vl64);
                vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl64);
                vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(vcontrib, z, vl64);
                score += (long long)__riscv_vmv_x_s_i64m1_i64(red);

                c += (int)vl;
            }
        }
    }

    if (score > 2147483647LL) {
        return 2147483647;
    }
    return (int)score;
}

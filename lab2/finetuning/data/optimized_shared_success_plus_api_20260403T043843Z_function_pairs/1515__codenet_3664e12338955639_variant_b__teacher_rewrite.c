/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1515
 * Dataset record id: teacher::codenet_3664e12338955639_variant_b::grounded_direct_v1
 * sample_id: codenet_3664e12338955639_variant_b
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
int extract_value_points_with_neighborhood_sum(const int *matrix, int rows, int cols, int value, int *out_row, int *out_col, int *out_sum, int capacity)
{
    int total_found = 0;
    int stored = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0 || capacity < 0)
    {
        return 0;
    }
    if (capacity > 0 && (out_row == 0 || out_col == 0 || out_sum == 0))
    {
        return 0;
    }

    for (int block_r = 0; block_r < rows; block_r += 4)
    {
        int r_end = block_r + 4;
        if (r_end > rows)
        {
            r_end = rows;
        }

        for (int block_c = 0; block_c < cols; block_c += 4)
        {
            int c_end = block_c + 4;
            if (c_end > cols)
            {
                c_end = cols;
            }

            for (int i = block_r; i < r_end; ++i)
            {
                const int *row_ptr = matrix + i * cols;

                for (int j = block_c; j < c_end; ++j)
                {
                    if (row_ptr[j] == value)
                    {
                        int neighborhood_sum = 0;

                        for (int ni = i - 1; ni <= i + 1; ++ni)
                        {
                            if (ni < 0 || ni >= rows)
                            {
                                continue;
                            }

                            const int *nrow = matrix + ni * cols;
                            int left = j - 1;
                            int right = j + 1;

                            if (left < 0)
                            {
                                left = 0;
                            }
                            if (right >= cols)
                            {
                                right = cols - 1;
                            }

                            for (int nj = left; nj <= right; ++nj)
                            {
                                neighborhood_sum += nrow[nj];
                            }
                        }

                        if (stored < capacity)
                        {
                            out_row[stored] = i;
                            out_col[stored] = j;
                            out_sum[stored] = neighborhood_sum;
                            stored++;
                        }

                        total_found++;
                    }
                }
            }
        }
    }

    return total_found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_value_points_with_neighborhood_sum(const int *matrix, int rows, int cols, int value, int *out_row, int *out_col, int *out_sum,
                                               int capacity)
{
    int total_found = 0;
    int stored = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0 || capacity < 0) {
        return 0;
    }
    if (capacity > 0 && (out_row == 0 || out_col == 0 || out_sum == 0)) {
        return 0;
    }

    for (int block_r = 0; block_r < rows; block_r += 4) {
        int r_end = block_r + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int block_c = 0; block_c < cols; block_c += 4) {
            int c_end = block_c + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int i = block_r; i < r_end; ++i) {
                const int *row_ptr = matrix + (ptrdiff_t)i * (ptrdiff_t)cols;

                if (cols < 3 || i <= 0 || i >= rows - 1) {
                    for (int j = block_c; j < c_end; ++j) {
                        if (row_ptr[j] == value) {
                            int neighborhood_sum = 0;

                            for (int ni = i - 1; ni <= i + 1; ++ni) {
                                if (ni < 0 || ni >= rows) {
                                    continue;
                                }

                                const int *nrow = matrix + (ptrdiff_t)ni * (ptrdiff_t)cols;
                                int left = j - 1;
                                int right = j + 1;

                                if (left < 0) {
                                    left = 0;
                                }
                                if (right >= cols) {
                                    right = cols - 1;
                                }

                                for (int nj = left; nj <= right; ++nj) {
                                    neighborhood_sum += nrow[nj];
                                }
                            }

                            if (stored < capacity) {
                                out_row[stored] = i;
                                out_col[stored] = j;
                                out_sum[stored] = neighborhood_sum;
                                stored++;
                            }

                            total_found++;
                        }
                    }
                    continue;
                }

                const int *row_prev = matrix + (ptrdiff_t)(i - 1) * (ptrdiff_t)cols;
                const int *row_cur = row_ptr;
                const int *row_next = matrix + (ptrdiff_t)(i + 1) * (ptrdiff_t)cols;

                int vec_start = block_c;
                if (vec_start < 1) {
                    vec_start = 1;
                }
                int vec_end = c_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                for (int j = block_c; j < vec_start; ++j) {
                    if (row_cur[j] == value) {
                        int neighborhood_sum = 0;

                        for (int ni = i - 1; ni <= i + 1; ++ni) {
                            const int *nrow = matrix + (ptrdiff_t)ni * (ptrdiff_t)cols;
                            int left = j - 1;
                            int right = j + 1;

                            if (left < 0) {
                                left = 0;
                            }
                            if (right >= cols) {
                                right = cols - 1;
                            }

                            for (int nj = left; nj <= right; ++nj) {
                                neighborhood_sum += nrow[nj];
                            }
                        }

                        if (stored < capacity) {
                            out_row[stored] = i;
                            out_col[stored] = j;
                            out_sum[stored] = neighborhood_sum;
                            stored++;
                        }

                        total_found++;
                    }
                }

                for (int j = vec_start; j < vec_end;) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));
                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

                    const vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j - 1)), vl);
                    const vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + j), vl);
                    const vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j + 1)), vl);
                    const vint32m1_t sum_prev = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(p0, p1, vl), p2, vl);

                    const vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j - 1)), vl);
                    const vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);
                    const vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j + 1)), vl);
                    const vint32m1_t sum_cur = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(c0, c1, vl), c2, vl);

                    const vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j - 1)), vl);
                    const vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + j), vl);
                    const vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j + 1)), vl);
                    const vint32m1_t sum_next = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(n0, n1, vl), n2, vl);

                    const vint32m1_t sum_all =
                        __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(sum_prev, sum_cur, vl), sum_next, vl);

                    const vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);
                    const vbool32_t mval = __riscv_vmseq_vx_i32m1_b32(vcur, (int32_t)value, vl);

                    const size_t found = __riscv_vcpop_m_b32(mval, vl);
                    total_found += (int)found;

                    if (found != 0 && stored < capacity) {
                        int32_t sum_buf[4];
                        __riscv_vse32_v_i32m1(sum_buf, sum_all, vl);

                        vbool32_t m = mval;
                        while (stored < capacity) {
                            const ptrdiff_t idx = __riscv_vfirst_m_b32(m, vl);
                            if (idx < 0) {
                                break;
                            }

                            out_row[stored] = i;
                            out_col[stored] = j + (int)idx;
                            out_sum[stored] = (int)sum_buf[idx];
                            stored++;

                            const vbool32_t midx = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)idx, vl);
                            m = __riscv_vmxor_mm_b32(m, midx, vl);
                        }
                    }

                    j += (int)vl;
                }

                for (int j = vec_end; j < c_end; ++j) {
                    if (row_cur[j] == value) {
                        int neighborhood_sum = 0;

                        for (int ni = i - 1; ni <= i + 1; ++ni) {
                            const int *nrow = matrix + (ptrdiff_t)ni * (ptrdiff_t)cols;
                            int left = j - 1;
                            int right = j + 1;

                            if (left < 0) {
                                left = 0;
                            }
                            if (right >= cols) {
                                right = cols - 1;
                            }

                            for (int nj = left; nj <= right; ++nj) {
                                neighborhood_sum += nrow[nj];
                            }
                        }

                        if (stored < capacity) {
                            out_row[stored] = i;
                            out_col[stored] = j;
                            out_sum[stored] = neighborhood_sum;
                            stored++;
                        }

                        total_found++;
                    }
                }
            }
        }
    }

    return total_found;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3108
 * Dataset record id: teacher::codenet_751560c26d69bbd5_variant_b::grounded_direct_v1
 * sample_id: codenet_751560c26d69bbd5_variant_b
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
void blockwise_neighborhood_average(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int i = br; i < r_end; ++i) {
                for (int j = bc; j < c_end; ++j) {
                    long long sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + ni * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    dst[i * stride + j] = (int)(sum / count);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_neighborhood_average(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    if (src == dst) {
        for (int br = 0; br < rows; br += block_h) {
            int r_end = br + block_h;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += block_w) {
                int c_end = bc + block_w;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int i = br; i < r_end; ++i) {
                    for (int j = bc; j < c_end; ++j) {
                        long long sum = 0;
                        int count = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if (ni < 0 || ni >= rows) {
                                continue;
                            }

                            const int *row_ptr = src + ni * stride;
                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if (nj < 0 || nj >= cols) {
                                    continue;
                                }
                                sum += row_ptr[nj];
                                ++count;
                            }
                        }

                        dst[i * stride + j] = (int)(sum / count);
                    }
                }
            }
        }
        return;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int i = br; i < r_end; ++i) {
                const int *row_up = (i > 0) ? (src + (i - 1) * stride) : (const int *)0;
                const int *row_mid = src + i * stride;
                const int *row_dn = (i + 1 < rows) ? (src + (i + 1) * stride) : (const int *)0;
                int row_count = 1 + (row_up ? 1 : 0) + (row_dn ? 1 : 0);
                int interior_div = row_count * 3;

                int j = bc;
                int vec_start = (bc > 1) ? bc : 1;
                int vec_end = (c_end < (cols - 1)) ? c_end : (cols - 1);

                for (; j < vec_start; ++j) {
                    long long sum = 0;
                    int count = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *row_ptr = src + ni * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }
                    dst[i * stride + j] = (int)(sum / count);
                }

                while (j < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));

                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    if (row_up) {
                        vint32m1_t v0 = __riscv_vle32_v_i32m1(row_up + j - 1, vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(row_up + j, vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1(row_up + j + 1, vl);
                        vint32m1_t vt = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        vt = __riscv_vadd_vv_i32m1(vt, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vt, vl);
                    }

                    {
                        vint32m1_t v0 = __riscv_vle32_v_i32m1(row_mid + j - 1, vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(row_mid + j, vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1(row_mid + j + 1, vl);
                        vint32m1_t vt = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        vt = __riscv_vadd_vv_i32m1(vt, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vt, vl);
                    }

                    if (row_dn) {
                        vint32m1_t v0 = __riscv_vle32_v_i32m1(row_dn + j - 1, vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(row_dn + j, vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1(row_dn + j + 1, vl);
                        vint32m1_t vt = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        vt = __riscv_vadd_vv_i32m1(vt, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vt, vl);
                    }

                    vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, interior_div, vl);
                    __riscv_vse32_v_i32m1(dst + i * stride + j, vout, vl);

                    j += (int)vl;
                }

                for (; j < c_end; ++j) {
                    long long sum = 0;
                    int count = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *row_ptr = src + ni * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }
                    dst[i * stride + j] = (int)(sum / count);
                }
            }
        }
    }
}

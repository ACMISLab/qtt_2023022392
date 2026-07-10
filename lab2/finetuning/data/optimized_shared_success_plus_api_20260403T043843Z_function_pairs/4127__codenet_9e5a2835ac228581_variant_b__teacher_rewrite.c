/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4127
 * Dataset record id: teacher::codenet_9e5a2835ac228581_variant_b::grounded_direct_v1
 * sample_id: codenet_9e5a2835ac228581_variant_b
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
int tiled_neighbor_smooth(const int *src, int rows, int cols, int src_stride,
                          int *dst, int dst_stride, int tile_h, int tile_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    long long checksum = 0;

    for (int bi = 0; bi < rows; bi += tile_h) {
        int i_end = bi + tile_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += tile_w) {
            int j_end = bj + tile_w;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + ni * src_stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    int center = src[i * src_stride + j];
                    int value = (sum + center * 2) / (count + 2);
                    dst[i * dst_stride + j] = value;
                    checksum += (long long)value * (i + 1) * (j + 1);
                }
            }
        }
    }

    return (int)(checksum % 1000000007LL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighbor_smooth(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int tile_h, int tile_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    long long checksum = 0;

    for (int bi = 0; bi < rows; bi += tile_h) {
        int i_end = bi + tile_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += tile_w) {
            int j_end = bj + tile_w;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int *dst_row = dst + (ptrdiff_t)i * (ptrdiff_t)dst_stride;

                if (i <= 0 || i >= rows - 1) {
                    for (int j = bj; j < j_end; ++j) {
                        int sum = 0;
                        int count = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if ((unsigned)ni >= (unsigned)rows) {
                                continue;
                            }
                            const int *row_ptr = src + (ptrdiff_t)ni * (ptrdiff_t)src_stride;
                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if ((unsigned)nj >= (unsigned)cols) {
                                    continue;
                                }
                                sum += row_ptr[nj];
                                ++count;
                            }
                        }

                        int center = src[(ptrdiff_t)i * (ptrdiff_t)src_stride + j];
                        int value = (sum + center * 2) / (count + 2);
                        dst_row[j] = value;
                        checksum += (long long)value * (long long)(i + 1) * (long long)(j + 1);
                    }
                    continue;
                }

                int vec_start = (bj < 1) ? 1 : bj;
                int vec_end = (j_end > (cols - 1)) ? (cols - 1) : j_end;

                for (int j = bj; j < vec_start; ++j) {
                    int sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if ((unsigned)ni >= (unsigned)rows) {
                            continue;
                        }
                        const int *row_ptr = src + (ptrdiff_t)ni * (ptrdiff_t)src_stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if ((unsigned)nj >= (unsigned)cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    int center = src[(ptrdiff_t)i * (ptrdiff_t)src_stride + j];
                    int value = (sum + center * 2) / (count + 2);
                    dst_row[j] = value;
                    checksum += (long long)value * (long long)(i + 1) * (long long)(j + 1);
                }

                if (vec_start < vec_end) {
                    const int *row_m1 = src + (ptrdiff_t)(i - 1) * (ptrdiff_t)src_stride;
                    const int *row_0 = src + (ptrdiff_t)i * (ptrdiff_t)src_stride;
                    const int *row_p1 = src + (ptrdiff_t)(i + 1) * (ptrdiff_t)src_stride;
                    const long long i1 = (long long)(i + 1);

                    int j = vec_start;
                    while (j < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));

                        const int *r0 = row_m1 + (j - 1);
                        const int *r1 = row_0 + (j - 1);
                        const int *r2 = row_p1 + (j - 1);

                        vint32m1_t r0_l = __riscv_vle32_v_i32m1((const int32_t *)r0, vl);
                        vint32m1_t r0_c = __riscv_vle32_v_i32m1((const int32_t *)(r0 + 1), vl);
                        vint32m1_t r0_r = __riscv_vle32_v_i32m1((const int32_t *)(r0 + 2), vl);

                        vint32m1_t r1_l = __riscv_vle32_v_i32m1((const int32_t *)r1, vl);
                        vint32m1_t r1_c = __riscv_vle32_v_i32m1((const int32_t *)(r1 + 1), vl);
                        vint32m1_t r1_r = __riscv_vle32_v_i32m1((const int32_t *)(r1 + 2), vl);

                        vint32m1_t r2_l = __riscv_vle32_v_i32m1((const int32_t *)r2, vl);
                        vint32m1_t r2_c = __riscv_vle32_v_i32m1((const int32_t *)(r2 + 1), vl);
                        vint32m1_t r2_r = __riscv_vle32_v_i32m1((const int32_t *)(r2 + 2), vl);

                        vint32m1_t sum0 = __riscv_vadd_vv_i32m1(r0_l, r0_c, vl);
                        sum0 = __riscv_vadd_vv_i32m1(sum0, r0_r, vl);

                        vint32m1_t sum1 = __riscv_vadd_vv_i32m1(r1_l, r1_c, vl);
                        sum1 = __riscv_vadd_vv_i32m1(sum1, r1_r, vl);

                        vint32m1_t sum2 = __riscv_vadd_vv_i32m1(r2_l, r2_c, vl);
                        sum2 = __riscv_vadd_vv_i32m1(sum2, r2_r, vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(sum0, sum1, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, sum2, vl);

                        vint32m1_t numerator = __riscv_vadd_vv_i32m1(sum, r1_c, vl);
                        numerator = __riscv_vadd_vv_i32m1(numerator, r1_c, vl);

                        // count == 9 for interior, so denom == 11
                        vint32m1_t vval = __riscv_vdiv_vx_i32m1(numerator, 11, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst_row + j), vval, vl);

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (uint32_t)(j + 1), vl);
                        vint64m2_t vprod = __riscv_vwmulsu_vv_i64m2(vval, vj, vl);
                        vprod = __riscv_vmul_vx_i64m2(vprod, i1, vl);

                        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, vl);
                        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vprod, vinit, vl);
                        checksum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

                        j += (int)vl;
                    }
                }

                for (int jj = vec_end; jj < j_end; ++jj) {
                    int sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if ((unsigned)ni >= (unsigned)rows) {
                            continue;
                        }
                        const int *row_ptr = src + (ptrdiff_t)ni * (ptrdiff_t)src_stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = jj + dj;
                            if ((unsigned)nj >= (unsigned)cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    int center = src[(ptrdiff_t)i * (ptrdiff_t)src_stride + jj];
                    int value = (sum + center * 2) / (count + 2);
                    dst_row[jj] = value;
                    checksum += (long long)value * (long long)(i + 1) * (long long)(jj + 1);
                }
            }
        }
    }

    return (int)(checksum % 1000000007LL);
}

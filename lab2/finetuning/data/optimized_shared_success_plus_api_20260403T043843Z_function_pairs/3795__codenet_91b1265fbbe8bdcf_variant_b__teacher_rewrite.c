/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3795
 * Dataset record id: teacher::codenet_91b1265fbbe8bdcf_variant_b::grounded_direct_v1
 * sample_id: codenet_91b1265fbbe8bdcf_variant_b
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
void blocked_neighbor_average(const int *src, int *dst, int rows, int cols, int stride, int block_size) {
    if (rows <= 0 || cols <= 0 || stride <= 0) {
        return;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int r = i + di;
                        if (r < 0 || r >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + r * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int c = j + dj;
                            if (c < 0 || c >= cols) {
                                continue;
                            }
                            sum += row_ptr[c];
                            ++count;
                        }
                    }

                    dst[i * stride + j] = sum / count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighbor_average(const int *src, int *dst, int rows, int cols, int stride, int block_size)
{
    if (rows <= 0 || cols <= 0 || stride <= 0) {
        return;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *row_m1 = (i > 0) ? (src + (i - 1) * stride) : (const int *)0;
                const int *row_0 = src + i * stride;
                const int *row_p1 = (i + 1 < rows) ? (src + (i + 1) * stride) : (const int *)0;

                int valid_rows = 1 + (row_m1 != (const int *)0) + (row_p1 != (const int *)0);
                int interior_count = valid_rows * 3;

                int vec_start = bj < 1 ? 1 : bj;
                int vec_end = j_end > (cols - 1) ? (cols - 1) : j_end;

                for (int j = bj; j < vec_start; ++j) {
                    int sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int r = i + di;
                        if (r < 0 || r >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + r * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int c = j + dj;
                            if (c < 0 || c >= cols) {
                                continue;
                            }
                            sum += row_ptr[c];
                            ++count;
                        }
                    }

                    dst[i * stride + j] = sum / count;
                }

                for (int j = vec_start; j < vec_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    if (row_m1 != (const int *)0) {
                        vint32m1_t v0 = __riscv_vle32_v_i32m1(row_m1 + (j - 1), vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(row_m1 + j, vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1(row_m1 + (j + 1), vl);
                        vint32m1_t t = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        t = __riscv_vadd_vv_i32m1(t, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, t, vl);
                    }

                    {
                        vint32m1_t v0 = __riscv_vle32_v_i32m1(row_0 + (j - 1), vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(row_0 + j, vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1(row_0 + (j + 1), vl);
                        vint32m1_t t = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        t = __riscv_vadd_vv_i32m1(t, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, t, vl);
                    }

                    if (row_p1 != (const int *)0) {
                        vint32m1_t v0 = __riscv_vle32_v_i32m1(row_p1 + (j - 1), vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(row_p1 + j, vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1(row_p1 + (j + 1), vl);
                        vint32m1_t t = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        t = __riscv_vadd_vv_i32m1(t, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, t, vl);
                    }

                    vint32m1_t vsign = __riscv_vsra_vx_i32m1(vsum, 31, vl);
                    vint32m1_t vabs = __riscv_vxor_vv_i32m1(vsum, vsign, vl);
                    vabs = __riscv_vsub_vv_i32m1(vabs, vsign, vl);
                    vuint32m1_t vabs_u = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

                    vuint32m1_t qmag_u;
                    if (interior_count == 9) {
                        qmag_u = __riscv_vmulhu_vx_u32m1(vabs_u, 0x38E38E39u, vl);
                        qmag_u = __riscv_vsrl_vx_u32m1(qmag_u, 1, vl);
                    } else if (interior_count == 6) {
                        qmag_u = __riscv_vmulhu_vx_u32m1(vabs_u, 0xAAAAAAABu, vl);
                        qmag_u = __riscv_vsrl_vx_u32m1(qmag_u, 2, vl);
                    } else {
                        qmag_u = __riscv_vmulhu_vx_u32m1(vabs_u, 0xAAAAAAABu, vl);
                        qmag_u = __riscv_vsrl_vx_u32m1(qmag_u, 1, vl);
                    }

                    vint32m1_t qmag = __riscv_vreinterpret_v_u32m1_i32m1(qmag_u);
                    vint32m1_t vout = __riscv_vxor_vv_i32m1(qmag, vsign, vl);
                    vout = __riscv_vsub_vv_i32m1(vout, vsign, vl);
                    __riscv_vse32_v_i32m1(dst + i * stride + j, vout, vl);

                    j += (int)vl;
                }

                for (int j = vec_end; j < j_end; ++j) {
                    int sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int r = i + di;
                        if (r < 0 || r >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + r * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int c = j + dj;
                            if (c < 0 || c >= cols) {
                                continue;
                            }
                            sum += row_ptr[c];
                            ++count;
                        }
                    }

                    dst[i * stride + j] = sum / count;
                }
            }
        }
    }
}

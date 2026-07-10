/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1790
 * Dataset record id: teacher::codenet_4029f75721fa0a78_variant_b::grounded_direct_v1
 * sample_id: codenet_4029f75721fa0a78_variant_b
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
void blocked_neighbor_average_i32(const int *src, int rows, int cols, int src_stride,
                                  int *dst, int dst_stride, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (src_stride < cols || dst_stride < cols) {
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

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * src_stride;
                for (int c = bc; c < c_end; ++c) {
                    int sum = row[c];
                    int cnt = 1;

                    if (r > 0) {
                        const int *up = src + (r - 1) * src_stride;
                        sum += up[c];
                        ++cnt;
                        if (c > 0) {
                            sum += up[c - 1];
                            ++cnt;
                        }
                        if (c + 1 < cols) {
                            sum += up[c + 1];
                            ++cnt;
                        }
                    }

                    if (r + 1 < rows) {
                        const int *down = src + (r + 1) * src_stride;
                        sum += down[c];
                        ++cnt;
                        if (c > 0) {
                            sum += down[c - 1];
                            ++cnt;
                        }
                        if (c + 1 < cols) {
                            sum += down[c + 1];
                            ++cnt;
                        }
                    }

                    if (c > 0) {
                        sum += row[c - 1];
                        ++cnt;
                    }
                    if (c + 1 < cols) {
                        sum += row[c + 1];
                        ++cnt;
                    }

                    dst[r * dst_stride + c] = sum / cnt;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighbor_average_i32(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (src_stride < cols || dst_stride < cols) {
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

            for (int r = br; r < r_end; ++r) {
                const int *up = (r > 0) ? (src + (r - 1) * src_stride) : (const int *)0;
                const int *row = src + r * src_stride;
                const int *down = (r + 1 < rows) ? (src + (r + 1) * src_stride) : (const int *)0;
                int *out = dst + r * dst_stride;

                if (r > 0 && r + 1 < rows) {
                    int interior_start = bc > 1 ? bc : 1;
                    int interior_end = c_end < (cols - 1) ? c_end : (cols - 1);

                    for (int c = bc; c < interior_start; ++c) {
                        int sum = row[c];
                        int cnt = 1;
                        sum += up[c];
                        ++cnt;
                        if (c > 0) {
                            sum += up[c - 1];
                            ++cnt;
                        }
                        if (c + 1 < cols) {
                            sum += up[c + 1];
                            ++cnt;
                        }
                        sum += down[c];
                        ++cnt;
                        if (c > 0) {
                            sum += down[c - 1];
                            ++cnt;
                        }
                        if (c + 1 < cols) {
                            sum += down[c + 1];
                            ++cnt;
                        }
                        if (c > 0) {
                            sum += row[c - 1];
                            ++cnt;
                        }
                        if (c + 1 < cols) {
                            sum += row[c + 1];
                            ++cnt;
                        }
                        out[c] = sum / cnt;
                    }

                    int c = interior_start;
                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vint32m1_t v_up_l = __riscv_vle32_v_i32m1((const int32_t *)(up + c - 1), vl);
                        vint32m1_t v_up_c = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
                        vint32m1_t v_up_r = __riscv_vle32_v_i32m1((const int32_t *)(up + c + 1), vl);

                        vint32m1_t v_md_l = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                        vint32m1_t v_md_c = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                        vint32m1_t v_md_r = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);

                        vint32m1_t v_dn_l = __riscv_vle32_v_i32m1((const int32_t *)(down + c - 1), vl);
                        vint32m1_t v_dn_c = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                        vint32m1_t v_dn_r = __riscv_vle32_v_i32m1((const int32_t *)(down + c + 1), vl);

                        vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_up_l, v_up_c, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up_r, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_l, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_c, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_r, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_l, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_c, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_r, vl);

                        vint32m1_t v_avg = __riscv_vdiv_vx_i32m1(v_sum, 9, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(out + c), v_avg, vl);

                        c += (int)vl;
                    }

                    for (int cc = interior_end; cc < c_end; ++cc) {
                        int sum = row[cc];
                        int cnt = 1;
                        sum += up[cc];
                        ++cnt;
                        if (cc > 0) {
                            sum += up[cc - 1];
                            ++cnt;
                        }
                        if (cc + 1 < cols) {
                            sum += up[cc + 1];
                            ++cnt;
                        }
                        sum += down[cc];
                        ++cnt;
                        if (cc > 0) {
                            sum += down[cc - 1];
                            ++cnt;
                        }
                        if (cc + 1 < cols) {
                            sum += down[cc + 1];
                            ++cnt;
                        }
                        if (cc > 0) {
                            sum += row[cc - 1];
                            ++cnt;
                        }
                        if (cc + 1 < cols) {
                            sum += row[cc + 1];
                            ++cnt;
                        }
                        out[cc] = sum / cnt;
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        int sum = row[c];
                        int cnt = 1;

                        if (r > 0) {
                            sum += up[c];
                            ++cnt;
                            if (c > 0) {
                                sum += up[c - 1];
                                ++cnt;
                            }
                            if (c + 1 < cols) {
                                sum += up[c + 1];
                                ++cnt;
                            }
                        }

                        if (r + 1 < rows) {
                            sum += down[c];
                            ++cnt;
                            if (c > 0) {
                                sum += down[c - 1];
                                ++cnt;
                            }
                            if (c + 1 < cols) {
                                sum += down[c + 1];
                                ++cnt;
                            }
                        }

                        if (c > 0) {
                            sum += row[c - 1];
                            ++cnt;
                        }
                        if (c + 1 < cols) {
                            sum += row[c + 1];
                            ++cnt;
                        }

                        out[c] = sum / cnt;
                    }
                }
            }
        }
    }
}

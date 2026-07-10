/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5494
 * Dataset record id: teacher::codenet_da67d1481173e3f1_variant_b::grounded_direct_v1
 * sample_id: codenet_da67d1481173e3f1_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int smooth_blocks_2d(const int *src, int *dst, int *block_sum, int rows, int cols, int stride, int block_h, int block_w) {
    if (!src || !dst || !block_sum || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_cols = (cols + block_w - 1) / block_w;
    int total = 0;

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

            int local_sum = 0;
            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * stride;
                int *out_row = dst + r * stride;

                for (int c = bc; c < c_end; ++c) {
                    int acc = row[c];
                    int count = 1;

                    if (r > 0) {
                        acc += src[(r - 1) * stride + c];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        acc += src[(r + 1) * stride + c];
                        ++count;
                    }
                    if (c > 0) {
                        acc += row[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        acc += row[c + 1];
                        ++count;
                    }

                    int smoothed = acc / count;
                    out_row[c] = smoothed;
                    local_sum += smoothed;
                }
            }

            int block_idx = (br / block_h) * block_cols + (bc / block_w);
            block_sum[block_idx] = local_sum;
            total += local_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_blocks_2d(const int *src, int *dst, int *block_sum, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || !block_sum || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_cols = (cols + block_w - 1) / block_w;
    int total = 0;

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

            int local_sum = 0;

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * stride;
                int *out_row = dst + r * stride;
                const int *up_row = (r > 0) ? (src + (r - 1) * stride) : 0;
                const int *down_row = (r + 1 < rows) ? (src + (r + 1) * stride) : 0;

                int c = bc;

                if (c < c_end && c == 0) {
                    int acc = row[c];
                    int count = 1;
                    if (up_row) {
                        acc += up_row[c];
                        ++count;
                    }
                    if (down_row) {
                        acc += down_row[c];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        acc += row[c + 1];
                        ++count;
                    }
                    int smoothed = acc / count;
                    out_row[c] = smoothed;
                    local_sum += smoothed;
                    ++c;
                }

                int vec_end = c_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                if (c < vec_end) {
                    const int count = 3 + (up_row != 0) + (down_row != 0);

                    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                    vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

                    for (int cc = c; cc < vec_end; cc += (int)vlmax) {
                        const int rem = vec_end - cc;
                        if (rem >= (int)vlmax) {
                            vint32m1_t vsum = __riscv_vle32_v_i32m1(row + cc, vlmax);
                            if (up_row) {
                                vint32m1_t vup = __riscv_vle32_v_i32m1(up_row + cc, vlmax);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vlmax);
                            }
                            if (down_row) {
                                vint32m1_t vdown = __riscv_vle32_v_i32m1(down_row + cc, vlmax);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vlmax);
                            }

                            vint32m1_t vleft = __riscv_vle32_v_i32m1(row + cc - 1, vlmax);
                            vint32m1_t vright = __riscv_vle32_v_i32m1(row + cc + 1, vlmax);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vlmax);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vlmax);

                            vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, count, vlmax);
                            __riscv_vse32_v_i32m1(out_row + cc, vout, vlmax);

                            vint64m2_t w = __riscv_vwadd_vx_i64m2(vout, 0, vlmax);
                            vacc64 = __riscv_vadd_vv_i64m2(vacc64, w, vlmax);
                        } else {
                            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);
                            vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);

                            vint32m1_t vsum = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(row + cc), vlmax);
                            vsum = __riscv_vmerge_vxm_i32m1(vsum, 0, m_inactive, vlmax);

                            if (up_row) {
                                vint32m1_t vup =
                                    __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(up_row + cc), vlmax);
                                vup = __riscv_vmerge_vxm_i32m1(vup, 0, m_inactive, vlmax);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vlmax);
                            }
                            if (down_row) {
                                vint32m1_t vdown =
                                    __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(down_row + cc), vlmax);
                                vdown = __riscv_vmerge_vxm_i32m1(vdown, 0, m_inactive, vlmax);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vlmax);
                            }

                            vint32m1_t vleft =
                                __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(row + cc - 1), vlmax);
                            vint32m1_t vright =
                                __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(row + cc + 1), vlmax);
                            vleft = __riscv_vmerge_vxm_i32m1(vleft, 0, m_inactive, vlmax);
                            vright = __riscv_vmerge_vxm_i32m1(vright, 0, m_inactive, vlmax);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vlmax);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vlmax);

                            vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, count, vlmax);
                            vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_inactive, vlmax);
                            __riscv_vse32_v_i32m1_m(m_active, (int32_t *)(out_row + cc), vout, vlmax);

                            vint64m2_t w = __riscv_vwadd_vx_i64m2(vout, 0, vlmax);
                            vacc64 = __riscv_vadd_vv_i64m2(vacc64, w, vlmax);
                        }
                    }

                    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vzero1, vlmax);
                    local_sum += (int)__riscv_vmv_x_s_i64m1_i64(vred);
                    c = vec_end;
                }

                for (; c < c_end; ++c) {
                    int acc = row[c];
                    int count = 1;

                    if (up_row) {
                        acc += up_row[c];
                        ++count;
                    }
                    if (down_row) {
                        acc += down_row[c];
                        ++count;
                    }
                    if (c > 0) {
                        acc += row[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        acc += row[c + 1];
                        ++count;
                    }

                    int smoothed = acc / count;
                    out_row[c] = smoothed;
                    local_sum += smoothed;
                }
            }

            int block_idx = (br / block_h) * block_cols + (bc / block_w);
            block_sum[block_idx] = local_sum;
            total += local_sum;
        }
    }

    return total;
}

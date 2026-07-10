/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1837
 * Dataset record id: teacher::codenet_4211a46c66ff608e_variant_b::grounded_direct_v1
 * sample_id: codenet_4211a46c66ff608e_variant_b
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
int block_neighborhood_power_filter(const int *src, int *dst, int rows, int cols, int stride, int exponent) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || exponent < 0) {
        return -1;
    }

    int checksum = 0;

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            int base = src[rr * stride + cc];
                            int sign = 1;
                            if (base < 0) {
                                base = -base;
                                if (exponent & 1) {
                                    sign = -1;
                                }
                            }

                            int powered = 1;
                            for (int k = 0; k < exponent; ++k) {
                                powered *= base;
                            }

                            sum += sign * powered;
                            ++count;
                        }
                    }

                    int value = (count > 0) ? (sum / count) : 0;
                    dst[r * stride + c] = value;
                    checksum += (value ^ ((r + 1) * 31 + (c + 1) * 17));
                }
            }
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_power_filter(const int *src, int *dst, int rows, int cols, int stride, int exponent)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || exponent < 0) {
        return -1;
    }

    int checksum = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int base = src[rr * stride + cc];
                        int sign = 1;
                        if (base < 0) {
                            base = -base;
                            if (exponent & 1) {
                                sign = -1;
                            }
                        }
                        int powered = 1;
                        for (int k = 0; k < exponent; ++k) {
                            powered *= base;
                        }
                        sum += sign * powered;
                        ++count;
                    }
                }
                int value = (count > 0) ? (sum / count) : 0;
                dst[r * stride + c] = value;
                checksum += (value ^ ((r + 1) * 31 + (c + 1) * 17));
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int base = src[rr * stride + cc];
                    int sign = 1;
                    if (base < 0) {
                        base = -base;
                        if (exponent & 1) {
                            sign = -1;
                        }
                    }
                    int powered = 1;
                    for (int k = 0; k < exponent; ++k) {
                        powered *= base;
                    }
                    sum += sign * powered;
                    ++count;
                }
            }
            int value = (count > 0) ? (sum / count) : 0;
            dst[r * stride + c] = value;
            checksum += (value ^ ((r + 1) * 31 + (c + 1) * 17));
        }

        vint64m2_t vchk_acc = __riscv_vmv_v_x_i64m2(0LL, vlmax);
        int row_const = (r + 1) * 31;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *row0 = src + (r - 1) * stride;
            const int *row1 = src + r * stride;
            const int *row2 = src + (r + 1) * stride;

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + (c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + (c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + (c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + (c + 1), vl);

            vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

            if (exponent == 0) {
                sumv = __riscv_vmv_v_x_i32m1(9, vl);
            } else if (exponent == 1) {
                sumv = __riscv_vadd_vv_i32m1(v00, v01, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v02, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v10, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v11, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v12, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v20, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v21, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v22, vl);
            } else if (exponent == 2) {
                sumv = __riscv_vmul_vv_i32m1(v00, v00, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v01, v01, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v02, v02, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v10, v10, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v11, v11, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v12, v12, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v20, v20, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v21, v21, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(v22, v22, vl), vl);
            } else if (exponent == 3) {
                vint32m1_t p00 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v00, v00, vl), v00, vl);
                vint32m1_t p01 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v01, v01, vl), v01, vl);
                vint32m1_t p02 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v02, v02, vl), v02, vl);
                vint32m1_t p10 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v10, v10, vl), v10, vl);
                vint32m1_t p11 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v11, v11, vl), v11, vl);
                vint32m1_t p12 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v12, v12, vl), v12, vl);
                vint32m1_t p20 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v20, v20, vl), v20, vl);
                vint32m1_t p21 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v21, v21, vl), v21, vl);
                vint32m1_t p22 = __riscv_vmul_vv_i32m1(__riscv_vmul_vv_i32m1(v22, v22, vl), v22, vl);

                sumv = __riscv_vadd_vv_i32m1(p00, p01, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p02, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p10, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p11, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p12, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p20, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p21, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p22, vl);
            } else {
                vint32m1_t p00 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p01 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p02 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p10 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p11 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p12 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p20 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p21 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t p22 = __riscv_vmv_v_x_i32m1(1, vl);

                for (int k = 0; k < exponent; ++k) {
                    p00 = __riscv_vmul_vv_i32m1(p00, v00, vl);
                    p01 = __riscv_vmul_vv_i32m1(p01, v01, vl);
                    p02 = __riscv_vmul_vv_i32m1(p02, v02, vl);
                    p10 = __riscv_vmul_vv_i32m1(p10, v10, vl);
                    p11 = __riscv_vmul_vv_i32m1(p11, v11, vl);
                    p12 = __riscv_vmul_vv_i32m1(p12, v12, vl);
                    p20 = __riscv_vmul_vv_i32m1(p20, v20, vl);
                    p21 = __riscv_vmul_vv_i32m1(p21, v21, vl);
                    p22 = __riscv_vmul_vv_i32m1(p22, v22, vl);
                }

                sumv = __riscv_vadd_vv_i32m1(p00, p01, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p02, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p10, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p11, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p12, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p20, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p21, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p22, vl);
            }

            vint32m1_t vout = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
            __riscv_vse32_v_i32m1(dst + r * stride + c, vout, vl);

            vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
            vint32m1_t vcc1 = __riscv_vadd_vx_i32m1(vid_i, c + 1, vl);
            vint32m1_t vconst = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vcc1, 17, vl), row_const, vl);
            vint32m1_t vx = __riscv_vxor_vv_i32m1(vout, vconst, vl);
            vchk_acc = __riscv_vadd_vv_i64m2(vchk_acc, __riscv_vwmul_vx_i64m2(vx, 1, vl), vl);

            c += (int)vl;
        }

        vint64m1_t chk_red = __riscv_vredsum_vs_i64m2_i64m1(vchk_acc, __riscv_vmv_v_x_i64m1(0LL, vlmax), vlmax);
        checksum += (int)__riscv_vmv_x_s_i64m1_i64(chk_red);

        {
            int c = cols - 1;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int base = src[rr * stride + cc];
                    int sign = 1;
                    if (base < 0) {
                        base = -base;
                        if (exponent & 1) {
                            sign = -1;
                        }
                    }
                    int powered = 1;
                    for (int k = 0; k < exponent; ++k) {
                        powered *= base;
                    }
                    sum += sign * powered;
                    ++count;
                }
            }
            int value = (count > 0) ? (sum / count) : 0;
            dst[r * stride + c] = value;
            checksum += (value ^ ((r + 1) * 31 + (c + 1) * 17));
        }
    }

    return checksum;
}

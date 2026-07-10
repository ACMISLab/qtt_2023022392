/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3476
 * Dataset record id: teacher::codenet_84291abdce198882_variant_b::grounded_direct_v1
 * sample_id: codenet_84291abdce198882_variant_b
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
int block_neighbor_smooth(const int *src, int *dst, int rows, int cols, int stride, int block_size) {
    int br, bc, r, c, rr, cc;
    int total = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return -1;
    }

    for (br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) r_end = rows;

        for (bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) c_end = cols;

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int count = 0;

                    for (rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) continue;
                        const int *row_ptr = src + rr * stride;

                        for (cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) continue;
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }

                    dst[r * stride + c] = sum / count;
                    total += dst[r * stride + c];
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighbor_smooth(const int *src, int *dst, int rows, int cols, int stride, int block_size)
{
    int br, bc, r, c, rr, cc;
    int total = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return -1;
    }

    for (br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) r_end = rows;

        for (bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) c_end = cols;

            for (r = br; r < r_end; ++r) {
                int row_base = r * stride;

                if (r > 0 && r < rows - 1) {
                    int c_vec_start = bc < 1 ? 1 : bc;
                    int c_vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (c = bc; c < c_vec_start; ++c) {
                        int sum = 0;
                        int count = 0;
                        for (rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) continue;
                            const int *row_ptr = src + rr * stride;
                            for (cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols) continue;
                                sum += row_ptr[cc];
                                ++count;
                            }
                        }
                        dst[row_base + c] = sum / count;
                        total += dst[row_base + c];
                    }

                    {
                        const int *row_m1 = src + (r - 1) * stride;
                        const int *row_0 = src + r * stride;
                        const int *row_p1 = src + (r + 1) * stride;
                        int c_vec = c_vec_start;

                        if (c_vec_start < c_vec_end) {
                            size_t vlmax =
                                __riscv_vsetvl_e32m1((size_t)(c_vec_end - c_vec_start));
                            vint64m2_t vtot = __riscv_vmv_v_x_i64m2(0, vlmax);

                            while (c_vec < c_vec_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_vec_end - c_vec));

                                vint32m1_t m1_l = __riscv_vle32_v_i32m1(row_m1 + c_vec - 1, vl);
                                vint32m1_t m1_c = __riscv_vle32_v_i32m1(row_m1 + c_vec, vl);
                                vint32m1_t m1_r = __riscv_vle32_v_i32m1(row_m1 + c_vec + 1, vl);

                                vint32m1_t z0_l = __riscv_vle32_v_i32m1(row_0 + c_vec - 1, vl);
                                vint32m1_t z0_c = __riscv_vle32_v_i32m1(row_0 + c_vec, vl);
                                vint32m1_t z0_r = __riscv_vle32_v_i32m1(row_0 + c_vec + 1, vl);

                                vint32m1_t p1_l = __riscv_vle32_v_i32m1(row_p1 + c_vec - 1, vl);
                                vint32m1_t p1_c = __riscv_vle32_v_i32m1(row_p1 + c_vec, vl);
                                vint32m1_t p1_r = __riscv_vle32_v_i32m1(row_p1 + c_vec + 1, vl);

                                vint32m1_t s0 = __riscv_vadd_vv_i32m1(m1_l, m1_c, vl);
                                s0 = __riscv_vadd_vv_i32m1(s0, m1_r, vl);

                                vint32m1_t s1 = __riscv_vadd_vv_i32m1(z0_l, z0_c, vl);
                                s1 = __riscv_vadd_vv_i32m1(s1, z0_r, vl);

                                vint32m1_t s2 = __riscv_vadd_vv_i32m1(p1_l, p1_c, vl);
                                s2 = __riscv_vadd_vv_i32m1(s2, p1_r, vl);

                                vint32m1_t sumv = __riscv_vadd_vv_i32m1(s0, s1, vl);
                                sumv = __riscv_vadd_vv_i32m1(sumv, s2, vl);
                                vint32m1_t avg = __riscv_vdiv_vx_i32m1(sumv, 9, vl);

                                __riscv_vse32_v_i32m1(dst + row_base + c_vec, avg, vl);

                                vint64m2_t avg64 = __riscv_vwadd_vx_i64m2(avg, 0, vl);
                                vtot = __riscv_vadd_vv_i64m2(vtot, avg64, vl);

                                c_vec += (int)vl;
                            }

                            __riscv_vsetvl_e64m2(vlmax);
                            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(
                                vtot, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
                            total += (int)__riscv_vmv_x_s_i64m1_i64(red);
                        }
                    }

                    for (c = c_vec_end; c < c_end; ++c) {
                        int sum = 0;
                        int count = 0;
                        for (rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) continue;
                            const int *row_ptr = src + rr * stride;
                            for (cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols) continue;
                                sum += row_ptr[cc];
                                ++count;
                            }
                        }
                        dst[row_base + c] = sum / count;
                        total += dst[row_base + c];
                    }
                } else {
                    for (c = bc; c < c_end; ++c) {
                        int sum = 0;
                        int count = 0;
                        for (rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) continue;
                            const int *row_ptr = src + rr * stride;
                            for (cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols) continue;
                                sum += row_ptr[cc];
                                ++count;
                            }
                        }
                        dst[row_base + c] = sum / count;
                        total += dst[row_base + c];
                    }
                }
            }
        }
    }

    return total;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2909
 * Dataset record id: teacher::codenet_6b697b075c0f7527_variant_b::grounded_direct_v1
 * sample_id: codenet_6b697b075c0f7527_variant_b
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
int accumulate_tiled_neighbor_deltas(const int *src, int rows, int cols, int tile_h, int tile_w, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    int positive_count = 0;

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int rr = r - 1;

                    while (rr <= r + 1) {
                        if ((unsigned)rr < (unsigned)rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if ((unsigned)cc < (unsigned)cols) {
                                    sum += *(src + rr * cols + cc);
                                }
                                ++cc;
                            }
                        }
                        ++rr;
                    }

                    int center = *(src + r * cols + c);
                    int delta = sum - center * 9;
                    *(dst + r * cols + c) = delta;
                    if (delta > 0) {
                        ++positive_count;
                    }
                }
            }
        }
    }

    return positive_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_tiled_neighbor_deltas(const int *src, int rows, int cols, int tile_h, int tile_w, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    size_t total_elems = (size_t)rows * (size_t)cols;
    uintptr_t src_lo = (uintptr_t)src;
    uintptr_t src_hi = src_lo + total_elems * sizeof(int);
    uintptr_t dst_lo = (uintptr_t)dst;
    uintptr_t dst_hi = dst_lo + total_elems * sizeof(int);
    if (src_lo < dst_hi && dst_lo < src_hi) {
        int positive_count = 0;

        for (int br = 0; br < rows; br += tile_h) {
            int r_end = br + tile_h;
            if (r_end > rows) r_end = rows;

            for (int bc = 0; bc < cols; bc += tile_w) {
                int c_end = bc + tile_w;
                if (c_end > cols) c_end = cols;

                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        int sum = 0;
                        int rr = r - 1;

                        while (rr <= r + 1) {
                            if ((unsigned)rr < (unsigned)rows) {
                                int cc = c - 1;
                                while (cc <= c + 1) {
                                    if ((unsigned)cc < (unsigned)cols) {
                                        sum += *(src + rr * cols + cc);
                                    }
                                    ++cc;
                                }
                            }
                            ++rr;
                        }

                        int center = *(src + r * cols + c);
                        int delta = sum - center * 9;
                        *(dst + r * cols + c) = delta;
                        if (delta > 0) {
                            ++positive_count;
                        }
                    }
                }
            }
        }

        return positive_count;
    }

    const int *restrict src_r = src;
    int *restrict dst_r = dst;

    int positive_scalar = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlmax);
    vuint32m1_t vcount_acc = vzero;

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;

                if (r > 0 && r < rows - 1) {
                    int vec_start = bc < 1 ? 1 : bc;
                    int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (int c = bc; c < vec_start; ++c) {
                        int sum = 0;
                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if ((unsigned)rr < (unsigned)rows) {
                                int base = rr * cols;
                                for (int cc = c - 1; cc <= c + 1; ++cc) {
                                    if ((unsigned)cc < (unsigned)cols) {
                                        sum += src_r[base + cc];
                                    }
                                }
                            }
                        }
                        int center = src_r[row_off + c];
                        int delta = sum - center * 9;
                        dst_r[row_off + c] = delta;
                        if (delta > 0) {
                            ++positive_scalar;
                        }
                    }

                    const int *row_m1 = src_r + (r - 1) * cols;
                    const int *row_0 = src_r + r * cols;
                    const int *row_p1 = src_r + (r + 1) * cols;
                    int *dst_row = dst_r + row_off;

                    int c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        vint32m1_t s00 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                        vint32m1_t s01 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                        vint32m1_t s02 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
                        vint32m1_t s10 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                        vint32m1_t s11 = __riscv_vle32_v_i32m1(row_0 + c, vl);
                        vint32m1_t s12 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
                        vint32m1_t s20 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                        vint32m1_t s21 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                        vint32m1_t s22 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(s00, s01, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s02, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s10, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s11, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s12, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s20, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s21, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s22, vl);

                        vint32m1_t delta_v = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(s11, -9, vl), vl);

                        __riscv_vse32_v_i32m1(dst_row + c, delta_v, vl);

                        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(delta_v, 0, vl);
                        vuint32m1_t vcnt = __riscv_vmerge_vvm_u32m1(vzero, vone, m_pos, vl);
                        vcount_acc = __riscv_vadd_vv_u32m1(vcount_acc, vcnt, vl);

                        c += (int)vl;
                    }

                    for (int cc = vec_end; cc < c_end; ++cc) {
                        int sum = 0;
                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if ((unsigned)rr < (unsigned)rows) {
                                int base = rr * cols;
                                for (int c2 = cc - 1; c2 <= cc + 1; ++c2) {
                                    if ((unsigned)c2 < (unsigned)cols) {
                                        sum += src_r[base + c2];
                                    }
                                }
                            }
                        }
                        int center = src_r[row_off + cc];
                        int delta = sum - center * 9;
                        dst_r[row_off + cc] = delta;
                        if (delta > 0) {
                            ++positive_scalar;
                        }
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        int sum = 0;
                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if ((unsigned)rr < (unsigned)rows) {
                                int base = rr * cols;
                                for (int cc = c - 1; cc <= c + 1; ++cc) {
                                    if ((unsigned)cc < (unsigned)cols) {
                                        sum += src_r[base + cc];
                                    }
                                }
                            }
                        }
                        int center = src_r[row_off + c];
                        int delta = sum - center * 9;
                        dst_r[row_off + c] = delta;
                        if (delta > 0) {
                            ++positive_scalar;
                        }
                    }
                }
            }
        }
    }

    uint32_t positive_vec = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(vcount_acc, vzero, vlmax));
    return positive_scalar + (int)positive_vec;
}

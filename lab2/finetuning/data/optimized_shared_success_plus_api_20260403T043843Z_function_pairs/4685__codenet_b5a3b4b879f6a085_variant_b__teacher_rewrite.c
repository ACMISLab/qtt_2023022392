/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4685
 * Dataset record id: teacher::codenet_b5a3b4b879f6a085_variant_b::grounded_direct_v1
 * sample_id: codenet_b5a3b4b879f6a085_variant_b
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
void compute_block_neighborhood_score(const int *src, int rows, int cols,
                                      const int *factors, int factor_count,
                                      int block_h, int block_w, int *dst)
{
    if (!src || !dst || !factors || rows <= 0 || cols <= 0 ||
        block_h <= 0 || block_w <= 0 || factor_count <= 0) {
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

            int block_score = 0;
            int kept = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int value = src[r * cols + c];
                    int skip = 0;

                    for (int k = 0; k < factor_count; ++k) {
                        int f = factors[k];
                        if (f != 0 && value % f == 0) {
                            skip = 1;
                            break;
                        }
                    }

                    if (skip) {
                        continue;
                    }

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int local_sum = 0;
                    int local_count = 0;
                    for (int nr = r0; nr <= r1; ++nr) {
                        for (int nc = c0; nc <= c1; ++nc) {
                            local_sum += src[nr * cols + nc];
                            ++local_count;
                        }
                    }

                    block_score += local_sum / local_count;
                    ++kept;
                }
            }

            int write_value = (kept > 0) ? (block_score / kept) : 0;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    dst[r * cols + c] = write_value;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_block_neighborhood_score(const int *src, int rows, int cols, const int *factors, int factor_count, int block_h, int block_w, int *dst)
{
    if (!src || !dst || !factors || rows <= 0 || cols <= 0 ||
        block_h <= 0 || block_w <= 0 || factor_count <= 0) {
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

            int block_score = 0;
            int kept = 0;

            int vec_c0 = bc;
            if (vec_c0 < 1) {
                vec_c0 = 1;
            }
            int vec_c1 = c_end;
            if (vec_c1 > cols - 1) {
                vec_c1 = cols - 1;
            }
            int vec_len = vec_c1 - vec_c0;

            size_t vlmax = 0;
            vint32m1_t vsum;
            vint32m1_t vcnt;
            vint32m1_t vzero;
            vint32m1_t vone;
            int use_vec = (rows > 2 && cols > 2 && vec_len > 0);
            if (use_vec) {
                vlmax = __riscv_vsetvl_e32m1((size_t)vec_len);
                vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vone = __riscv_vmv_v_x_i32m1(1, vlmax);
                vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
                vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                if (use_vec && r > 0 && r < rows - 1) {
                    for (; c < vec_c0; ++c) {
                        int value = src[r * cols + c];
                        int skip = 0;
                        for (int k = 0; k < factor_count; ++k) {
                            int f = factors[k];
                            if (f != 0 && value % f == 0) {
                                skip = 1;
                                break;
                            }
                        }
                        if (skip) {
                            continue;
                        }

                        int r0 = (r > 0) ? (r - 1) : r;
                        int r1 = (r + 1 < rows) ? (r + 1) : r;
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;

                        int local_sum = 0;
                        int local_count = 0;
                        for (int nr = r0; nr <= r1; ++nr) {
                            for (int nc = c0; nc <= c1; ++nc) {
                                local_sum += src[nr * cols + nc];
                                ++local_count;
                            }
                        }

                        block_score += local_sum / local_count;
                        ++kept;
                    }

                    for (; c + (int)vlmax <= vec_c1; c += (int)vlmax) {
                        const int *row0 = src + r * cols + c;
                        vint32m1_t vval = __riscv_vle32_v_i32m1(row0, vlmax);

                        vbool32_t skip = __riscv_vmclr_m_b32(vlmax);
                        for (int k = 0; k < factor_count; ++k) {
                            int f = factors[k];
                            if (f == 0) {
                                continue;
                            }
                            vint32m1_t rem = __riscv_vrem_vx_i32m1(vval, f, vlmax);
                            vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vlmax);
                            skip = __riscv_vmor_mm_b32(skip, div0, vlmax);
                        }
                        vbool32_t accept = __riscv_vmnot_m_b32(skip, vlmax);

                        const int *row_m1 = src + (r - 1) * cols + c;
                        const int *row_p1 = src + (r + 1) * cols + c;

                        vint32m1_t t0 = __riscv_vle32_v_i32m1(row_m1 - 1, vlmax);
                        vint32m1_t t1 = __riscv_vle32_v_i32m1(row_m1, vlmax);
                        vint32m1_t t2 = __riscv_vle32_v_i32m1(row_m1 + 1, vlmax);
                        vint32m1_t m0 = __riscv_vle32_v_i32m1(row0 - 1, vlmax);
                        vint32m1_t m1 = vval;
                        vint32m1_t m2 = __riscv_vle32_v_i32m1(row0 + 1, vlmax);
                        vint32m1_t b0 = __riscv_vle32_v_i32m1(row_p1 - 1, vlmax);
                        vint32m1_t b1 = __riscv_vle32_v_i32m1(row_p1, vlmax);
                        vint32m1_t b2 = __riscv_vle32_v_i32m1(row_p1 + 1, vlmax);

                        vint32m1_t sumv = __riscv_vadd_vv_i32m1(t0, t1, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, t2, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m0, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m1, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m2, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b0, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b1, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b2, vlmax);

                        vint32m1_t vavg = __riscv_vdiv_vx_i32m1(sumv, 9, vlmax);
                        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vavg, accept, vlmax);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vlmax);

                        vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, accept, vlmax);
                        vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vlmax);
                    }
                }

                for (; c < c_end; ++c) {
                    int value = src[r * cols + c];
                    int skip = 0;

                    for (int k = 0; k < factor_count; ++k) {
                        int f = factors[k];
                        if (f != 0 && value % f == 0) {
                            skip = 1;
                            break;
                        }
                    }

                    if (skip) {
                        continue;
                    }

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int local_sum = 0;
                    int local_count = 0;
                    for (int nr = r0; nr <= r1; ++nr) {
                        for (int nc = c0; nc <= c1; ++nc) {
                            local_sum += src[nr * cols + nc];
                            ++local_count;
                        }
                    }

                    block_score += local_sum / local_count;
                    ++kept;
                }
            }

            if (use_vec) {
                vint32m1_t red_sum = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
                block_score += __riscv_vmv_x_s_i32m1_i32(red_sum);
                vint32m1_t red_cnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
                kept += __riscv_vmv_x_s_i32m1_i32(red_cnt);
            }

            int write_value = (kept > 0) ? (block_score / kept) : 0;

            for (int r = br; r < r_end; ++r) {
                int *out = dst + r * cols + bc;
                int remaining = c_end - bc;
                int offset = 0;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vv = __riscv_vmv_v_x_i32m1(write_value, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(out + offset), vv, vl);
                    offset += (int)vl;
                    remaining -= (int)vl;
                }
            }
        }
    }
}

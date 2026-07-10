/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7218
 * Dataset record id: teacher::codenet_18c41ab52735dac5_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18c41ab52735dac5_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
double blockwise_neighbor_accumulate(const double *src, double *dst, int rows, int cols, int stride, int block_size) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0.0;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    double total = 0.0;

    for (int br = 0; br < rows; br += block_size) {
        int br_end = br + block_size;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int bc_end = bc + block_size;
            if (bc_end > cols) {
                bc_end = cols;
            }

            for (int r = br; r < br_end; ++r) {
                const double *src_row = src + r * stride;
                double *dst_row = dst + r * stride;

                for (int c = bc; c < bc_end; ++c) {
                    double local_sum = 0.0;
                    int local_count = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const double *nbr_row = src + rr * stride;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local_sum += nbr_row[cc];
                            local_count++;
                        }
                    }

                    double weight = 1.0;
                    for (int i = local_count - 1; i > 0; --i) {
                        weight *= (double)i;
                    }

                    if (weight <= 0.0) {
                        dst_row[c] = 0.0;
                    } else {
                        double center = src_row[c];
                        dst_row[c] = center + (local_sum - center) / weight;
                    }

                    total += dst_row[c];
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double blockwise_neighbor_accumulate(const double *src, double *dst, int rows, int cols, int stride, int block_size)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0.0;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    const double inv_weight9 = 1.0 / 40320.0;
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vtot = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    double scalar_total = 0.0;

    for (int br = 0; br < rows; br += block_size) {
        int br_end = br + block_size;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int bc_end = bc + block_size;
            if (bc_end > cols) {
                bc_end = cols;
            }

            for (int r = br; r < br_end; ++r) {
                const double *src_row = src + r * stride;
                double *dst_row = dst + r * stride;

                if (rows < 3 || cols < 3 || r == 0 || r + 1 >= rows) {
                    for (int col = bc; col < bc_end; ++col) {
                        double local_sum = 0.0;
                        int local_count = 0;

                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            const double *nbr_row = src + rr * stride;
                            for (int cc = col - 1; cc <= col + 1; ++cc) {
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                local_sum += nbr_row[cc];
                                local_count++;
                            }
                        }

                        double weight = 1.0;
                        for (int i = local_count - 1; i > 0; --i) {
                            weight *= (double)i;
                        }

                        if (weight <= 0.0) {
                            dst_row[col] = 0.0;
                        } else {
                            double center = src_row[col];
                            dst_row[col] = center + (local_sum - center) / weight;
                        }

                        scalar_total += dst_row[col];
                    }
                    continue;
                }

                const double *rowm1 = src + (r - 1) * stride;
                const double *rowp1 = src + (r + 1) * stride;

                int vec_start = bc < 1 ? 1 : bc;
                int vec_end = bc_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                for (int col = bc; col < vec_start; ++col) {
                    double local_sum = 0.0;
                    int local_count = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const double *nbr_row = src + rr * stride;
                        for (int cc = col - 1; cc <= col + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local_sum += nbr_row[cc];
                            local_count++;
                        }
                    }

                    double weight = 1.0;
                    for (int i = local_count - 1; i > 0; --i) {
                        weight *= (double)i;
                    }

                    if (weight <= 0.0) {
                        dst_row[col] = 0.0;
                    } else {
                        double center = src_row[col];
                        dst_row[col] = center + (local_sum - center) / weight;
                    }

                    scalar_total += dst_row[col];
                }

                int c = vec_start;
                while (c + (int)vlmax <= vec_end) {
                    size_t vl = vlmax;

                    vfloat64m1_t s00 = __riscv_vle64_v_f64m1(rowm1 + c - 1, vl);
                    vfloat64m1_t s01 = __riscv_vle64_v_f64m1(rowm1 + c, vl);
                    vfloat64m1_t s02 = __riscv_vle64_v_f64m1(rowm1 + c + 1, vl);

                    vfloat64m1_t s10 = __riscv_vle64_v_f64m1(src_row + c - 1, vl);
                    vfloat64m1_t s11 = __riscv_vle64_v_f64m1(src_row + c, vl);
                    vfloat64m1_t s12 = __riscv_vle64_v_f64m1(src_row + c + 1, vl);

                    vfloat64m1_t s20 = __riscv_vle64_v_f64m1(rowp1 + c - 1, vl);
                    vfloat64m1_t s21 = __riscv_vle64_v_f64m1(rowp1 + c, vl);
                    vfloat64m1_t s22 = __riscv_vle64_v_f64m1(rowp1 + c + 1, vl);

                    vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(s00, s01, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, s02, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, s10, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, s11, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, s12, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, s20, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, s21, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, s22, vl);

                    vfloat64m1_t vcenter = s11;
                    vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vsum, vcenter, vl);
                    vfloat64m1_t vscaled = __riscv_vfmul_vf_f64m1(vdiff, inv_weight9, vl);
                    vfloat64m1_t vdst = __riscv_vfadd_vv_f64m1(vcenter, vscaled, vl);

                    __riscv_vse64_v_f64m1(dst_row + c, vdst, vl);
                    vtot = __riscv_vfadd_vv_f64m1(vtot, vdst, vl);

                    c += (int)vl;
                }

                for (int col = c; col < bc_end; ++col) {
                    double local_sum = 0.0;
                    int local_count = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const double *nbr_row = src + rr * stride;
                        for (int cc = col - 1; cc <= col + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local_sum += nbr_row[cc];
                            local_count++;
                        }
                    }

                    double weight = 1.0;
                    for (int i = local_count - 1; i > 0; --i) {
                        weight *= (double)i;
                    }

                    if (weight <= 0.0) {
                        dst_row[col] = 0.0;
                    } else {
                        double center = src_row[col];
                        dst_row[col] = center + (local_sum - center) / weight;
                    }

                    scalar_total += dst_row[col];
                }
            }
        }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vtot, vzero, vlmax);
    double vec_total = __riscv_vfmv_f_s_f64m1_f64(vred);

    return scalar_total + vec_total;
}

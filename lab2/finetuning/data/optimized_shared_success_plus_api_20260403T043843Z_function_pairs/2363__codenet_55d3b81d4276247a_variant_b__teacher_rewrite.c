/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2363
 * Dataset record id: teacher::codenet_55d3b81d4276247a_variant_b::grounded_direct_v1
 * sample_id: codenet_55d3b81d4276247a_variant_b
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
unsigned long long block_permutation_contrast_score(const int *matrix, int rows, int cols, int stride, int block_rows, int block_cols) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    unsigned long long total_score = 0;

    for (int br = 0; br < rows; br += block_rows) {
        for (int bc = 0; bc < cols; bc += block_cols) {
            int h = block_rows;
            int w = block_cols;
            if (br + h > rows) h = rows - br;
            if (bc + w > cols) w = cols - bc;

            int cell_count = h * w;
            if (cell_count <= 0) {
                continue;
            }

            unsigned long long numerator = 1;
            for (int i = 2; i <= cell_count; ++i) {
                numerator *= (unsigned long long)i;
            }

            unsigned long long denominator = 1;
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    int value = matrix[(br + r) * stride + (bc + c)];
                    int seen_before = 0;

                    for (int pr = 0; pr <= r && !seen_before; ++pr) {
                        int pc_end = (pr == r) ? c : w;
                        for (int pc = 0; pc < pc_end; ++pc) {
                            if (matrix[(br + pr) * stride + (bc + pc)] == value) {
                                seen_before = 1;
                                break;
                            }
                        }
                    }

                    if (!seen_before) {
                        int freq = 1;
                        for (int rr = r; rr < h; ++rr) {
                            int cc_start = (rr == r) ? (c + 1) : 0;
                            for (int cc = cc_start; cc < w; ++cc) {
                                if (matrix[(br + rr) * stride + (bc + cc)] == value) {
                                    ++freq;
                                }
                            }
                        }

                        for (int k = 2; k <= freq; ++k) {
                            denominator *= (unsigned long long)k;
                        }
                    }
                }
            }

            unsigned long long unique_orders = numerator / denominator;

            unsigned long long neighbor_sum = 0;
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    int center = matrix[(br + r) * stride + (bc + c)];

                    if (c + 1 < w) {
                        long long diff = (long long)center - (long long)matrix[(br + r) * stride + (bc + c + 1)];
                        if (diff < 0) diff = -diff;
                        neighbor_sum += (unsigned long long)diff;
                    }

                    if (r + 1 < h) {
                        long long diff = (long long)center - (long long)matrix[(br + r + 1) * stride + (bc + c)];
                        if (diff < 0) diff = -diff;
                        neighbor_sum += (unsigned long long)diff;
                    }
                }
            }

            total_score += unique_orders * (1ULL + neighbor_sum % (unsigned long long)(cell_count + 1));
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long block_permutation_contrast_score(const int *matrix, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    unsigned long long total_score = 0;

    for (int br = 0; br < rows; br += block_rows) {
        for (int bc = 0; bc < cols; bc += block_cols) {
            int h = block_rows;
            int w = block_cols;
            if (br + h > rows) h = rows - br;
            if (bc + w > cols) w = cols - bc;

            int cell_count = h * w;
            if (cell_count <= 0) {
                continue;
            }

            unsigned long long numerator = 1;
            for (int i = 2; i <= cell_count; ++i) {
                numerator *= (unsigned long long)i;
            }

            unsigned long long denominator = 1;
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    int value = matrix[(br + r) * stride + (bc + c)];
                    int seen_before = 0;

                    for (int pr = 0; pr <= r && !seen_before; ++pr) {
                        int pc_end = (pr == r) ? c : w;
                        for (int pc = 0; pc < pc_end; ++pc) {
                            if (matrix[(br + pr) * stride + (bc + pc)] == value) {
                                seen_before = 1;
                                break;
                            }
                        }
                    }

                    if (!seen_before) {
                        int freq = 1;
                        for (int rr = r; rr < h; ++rr) {
                            int cc_start = (rr == r) ? (c + 1) : 0;
                            for (int cc = cc_start; cc < w; ++cc) {
                                if (matrix[(br + rr) * stride + (bc + cc)] == value) {
                                    ++freq;
                                }
                            }
                        }

                        for (int k = 2; k <= freq; ++k) {
                            denominator *= (unsigned long long)k;
                        }
                    }
                }
            }

            unsigned long long unique_orders = numerator / denominator;

            unsigned long long neighbor_sum;
            {
                size_t vlmax = __riscv_vsetvl_e64m8((size_t)w);
                vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vlmax);

                if (w > 1) {
                    for (int r = 0; r < h; ++r) {
                        const int *rowp = matrix + (br + r) * stride + bc;
                        int len = w - 1;
                        for (int c = 0; c < len; ) {
                            size_t vl32 = __riscv_vsetvl_e32m4((size_t)(len - c));
                            vint32m4_t va32 = __riscv_vle32_v_i32m4((const int32_t *)(rowp + c), vl32);
                            vint32m4_t vb32 = __riscv_vle32_v_i32m4((const int32_t *)(rowp + c + 1), vl32);

                            size_t vl64 = __riscv_vsetvl_e64m8(vl32);
                            vint64m8_t va64 = __riscv_vsext_vf2_i64m8(va32, vl64);
                            vint64m8_t vb64 = __riscv_vsext_vf2_i64m8(vb32, vl64);
                            vint64m8_t vmax = __riscv_vmax_vv_i64m8(va64, vb64, vl64);
                            vint64m8_t vmin = __riscv_vmin_vv_i64m8(va64, vb64, vl64);
                            vint64m8_t vdiff = __riscv_vsub_vv_i64m8(vmax, vmin, vl64);
                            vacc = __riscv_vadd_vv_i64m8(vacc, vdiff, vl64);

                            c += (int)vl32;
                        }
                    }
                }

                if (h > 1) {
                    for (int r = 0; r + 1 < h; ++r) {
                        const int *row0 = matrix + (br + r) * stride + bc;
                        const int *row1 = matrix + (br + r + 1) * stride + bc;
                        int len = w;
                        for (int c = 0; c < len; ) {
                            size_t vl32 = __riscv_vsetvl_e32m4((size_t)(len - c));
                            vint32m4_t va32 = __riscv_vle32_v_i32m4((const int32_t *)(row0 + c), vl32);
                            vint32m4_t vb32 = __riscv_vle32_v_i32m4((const int32_t *)(row1 + c), vl32);

                            size_t vl64 = __riscv_vsetvl_e64m8(vl32);
                            vint64m8_t va64 = __riscv_vsext_vf2_i64m8(va32, vl64);
                            vint64m8_t vb64 = __riscv_vsext_vf2_i64m8(vb32, vl64);
                            vint64m8_t vmax = __riscv_vmax_vv_i64m8(va64, vb64, vl64);
                            vint64m8_t vmin = __riscv_vmin_vv_i64m8(va64, vb64, vl64);
                            vint64m8_t vdiff = __riscv_vsub_vv_i64m8(vmax, vmin, vl64);
                            vacc = __riscv_vadd_vv_i64m8(vacc, vdiff, vl64);

                            c += (int)vl32;
                        }
                    }
                }

                vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
                size_t vlred = __riscv_vsetvl_e64m8(vlmax);
                vint64m1_t vsum = __riscv_vredsum_vs_i64m8_i64m1(vacc, zero, vlred);
                neighbor_sum = (unsigned long long)__riscv_vmv_x_s_i64m1_i64(vsum);
            }

            total_score += unique_orders * (1ULL + neighbor_sum % (unsigned long long)(cell_count + 1));
        }
    }

    return total_score;
}

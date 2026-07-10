/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4408
 * Dataset record id: teacher::codenet_aa77fbbf73c2633e_variant_b::grounded_direct_v1
 * sample_id: codenet_aa77fbbf73c2633e_variant_b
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
int find_stable_block_pattern(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int tolerance)
{
    int sample_r[10];
    int sample_c[10];
    int row_sum[8];
    int col_sum[8];

    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (block_h < 2 || block_w < 2 || block_h > 8 || block_w > 8 || tolerance < 0) {
        return 0;
    }

    for (int mask = 0; mask < 1024; ++mask) {
        int sample_count = 0;

        for (int i = 0; i < 10; ++i) {
            sample_r[i] = -1;
            sample_c[i] = -1;
        }

        for (int bit = 0; bit < 10; ++bit) {
            if (((mask >> bit) & 1) != 0) {
                int rr = (bit * 3 + 1) % block_h;
                int cc = (bit * 5 + 2) % block_w;
                sample_r[sample_count] = rr;
                sample_c[sample_count] = cc;
                ++sample_count;
            }
        }

        if (sample_count < 4) {
            continue;
        }

        for (int top = 0; top <= rows - block_h; ++top) {
            for (int left = 0; left <= cols - block_w; ++left) {
                int total = 0;
                int ok = 1;

                for (int r = 0; r < block_h; ++r) {
                    row_sum[r] = 0;
                }
                for (int c = 0; c < block_w; ++c) {
                    col_sum[c] = 0;
                }

                for (int k = 0; k < sample_count; ++k) {
                    int rr = top + sample_r[k];
                    int cc = left + sample_c[k];
                    int v = matrix[rr * stride + cc];
                    row_sum[sample_r[k]] += v;
                    col_sum[sample_c[k]] += v;
                    total += v;
                }

                {
                    int avg = total / sample_count;
                    for (int k = 0; k < sample_count; ++k) {
                        int rr = top + sample_r[k];
                        int cc = left + sample_c[k];
                        int diff = matrix[rr * stride + cc] - avg;
                        if (diff < 0) {
                            diff = -diff;
                        }
                        if (diff > tolerance) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (ok) {
                    for (int r = 1; r < block_h; ++r) {
                        int diff = row_sum[r] - row_sum[r - 1];
                        if (diff < 0) {
                            diff = -diff;
                        }
                        if (diff > tolerance * sample_count) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (ok) {
                    for (int c = 1; c < block_w; ++c) {
                        int diff = col_sum[c] - col_sum[c - 1];
                        if (diff < 0) {
                            diff = -diff;
                        }
                        if (diff > tolerance * sample_count) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (ok) {
                    return 1;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_stable_block_pattern(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int tolerance)
{
    int sample_r[10];
    int sample_c[10];
    int row_sum[8];
    int col_sum[8];

    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (block_h < 2 || block_w < 2 || block_h > 8 || block_w > 8 || tolerance < 0) {
        return 0;
    }

    for (int mask = 0; mask < 1024; ++mask) {
        int sample_count = 0;

        for (int i = 0; i < 10; ++i) {
            sample_r[i] = -1;
            sample_c[i] = -1;
        }

        for (int bit = 0; bit < 10; ++bit) {
            if (((mask >> bit) & 1) != 0) {
                int rr = (bit * 3 + 1) % block_h;
                int cc = (bit * 5 + 2) % block_w;
                sample_r[sample_count] = rr;
                sample_c[sample_count] = cc;
                ++sample_count;
            }
        }

        if (sample_count < 4) {
            continue;
        }

        for (int top = 0; top <= rows - block_h; ++top) {
            for (int left = 0; left <= cols - block_w; ++left) {
                int total = 0;
                int ok = 1;
                int sampled_vals[10];

                for (int r = 0; r < block_h; ++r) {
                    row_sum[r] = 0;
                }
                for (int c = 0; c < block_w; ++c) {
                    col_sum[c] = 0;
                }

                for (int k = 0; k < sample_count; ++k) {
                    int rr = top + sample_r[k];
                    int cc = left + sample_c[k];
                    int v = matrix[rr * stride + cc];
                    sampled_vals[k] = v;
                    row_sum[sample_r[k]] += v;
                    col_sum[sample_c[k]] += v;
                    total += v;
                }

                {
                    int avg = total / sample_count;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)sample_count);
                    vint32m1_t vv =
                        __riscv_vle32_v_i32m1((const int32_t *)sampled_vals, vl);
                    vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vv, avg, vl);

                    vbool32_t mneg =
                        __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                    vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                    vint32m1_t vabs =
                        __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

                    vbool32_t mbad =
                        __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
                    if (__riscv_vcpop_m_b32(mbad, vl) != 0) {
                        ok = 0;
                    }
                }

                if (ok) {
                    for (int r = 1; r < block_h; ++r) {
                        int diff = row_sum[r] - row_sum[r - 1];
                        if (diff < 0) {
                            diff = -diff;
                        }
                        if (diff > tolerance * sample_count) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (ok) {
                    for (int c = 1; c < block_w; ++c) {
                        int diff = col_sum[c] - col_sum[c - 1];
                        if (diff < 0) {
                            diff = -diff;
                        }
                        if (diff > tolerance * sample_count) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (ok) {
                    return 1;
                }
            }
        }
    }

    return 0;
}

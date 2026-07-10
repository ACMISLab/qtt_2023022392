/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3408
 * Dataset record id: teacher::codenet_8154071c22bdee96_variant_b::grounded_direct_v1
 * sample_id: codenet_8154071c22bdee96_variant_b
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
int process_matrix_blocks(const int *src, int rows, int cols, int src_stride,
                          int *dst, int dst_stride,
                          int *factor_hist, int factor_cap)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }
    if (factor_cap > 0 && !factor_hist) {
        return 0;
    }

    int hist_len = 0;
    if (factor_cap > 0) {
        factor_hist[hist_len++] = 2;
    }

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            long long block_sum = 0;
            int block_count = 0;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    int v = src[r * src_stride + c];
                    if (v < 0) {
                        v = -v;
                    }
                    block_sum += v;
                    ++block_count;
                }
            }

            int candidate = (int)(block_sum / block_count);
            if (candidate < 2) {
                candidate = 2;
            }

            int flag = 0;
            for (int j = 0; j < hist_len; ++j) {
                int f = factor_hist[j];
                if (f > 1 && candidate != f && candidate % f == 0) {
                    flag = 1;
                    break;
                }
            }

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    long long local_sum = 0;
                    int local_count = 0;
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
                            local_sum += src[rr * src_stride + cc];
                            ++local_count;
                        }
                    }

                    int avg = (int)(local_sum / local_count);
                    dst[r * dst_stride + c] = flag ? avg : (avg + candidate);
                }
            }

            if (!flag && hist_len < factor_cap) {
                factor_hist[hist_len++] = candidate;
            }
        }
    }

    return hist_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process_matrix_blocks(const int *src, int rows, int cols, int src_stride,
                          int *dst, int dst_stride,
                          int *factor_hist, int factor_cap)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }
    if (factor_cap > 0 && !factor_hist) {
        return 0;
    }

    int hist_len = 0;
    if (factor_cap > 0) {
        factor_hist[hist_len++] = 2;
    }

    const size_t vl3 = __riscv_vsetvl_e32m1(3);

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            long long block_sum = 0;
            int block_count = 0;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    int v = src[r * src_stride + c];
                    if (v < 0) {
                        v = -v;
                    }
                    block_sum += v;
                    ++block_count;
                }
            }

            int candidate = (int)(block_sum / block_count);
            if (candidate < 2) {
                candidate = 2;
            }

            int flag = 0;
            for (int j = 0; j < hist_len; ++j) {
                int f = factor_hist[j];
                if (f > 1 && candidate != f && candidate % f == 0) {
                    flag = 1;
                    break;
                }
            }

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    long long local_sum = 0;
                    int local_count = 0;

                    if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                        const int32_t *p0 = (const int32_t *)&src[(r - 1) * src_stride + (c - 1)];
                        const int32_t *p1 = (const int32_t *)&src[r * src_stride + (c - 1)];
                        const int32_t *p2 = (const int32_t *)&src[(r + 1) * src_stride + (c - 1)];

                        vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl3);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl3);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl3);

                        vint64m2_t s0 = __riscv_vwadd_vx_i64m2(v0, 0, vl3);
                        vint64m2_t s1 = __riscv_vwadd_vx_i64m2(v1, 0, vl3);
                        vint64m2_t s2 = __riscv_vwadd_vx_i64m2(v2, 0, vl3);

                        vint64m2_t sum = __riscv_vadd_vv_i64m2(s0, s1, vl3);
                        sum = __riscv_vadd_vv_i64m2(sum, s2, vl3);

                        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(sum, vzero64, vl3);
                        local_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
                        local_count = 9;
                    } else {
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
                                local_sum += src[rr * src_stride + cc];
                                ++local_count;
                            }
                        }
                    }

                    int avg = (int)(local_sum / local_count);
                    dst[r * dst_stride + c] = flag ? avg : (avg + candidate);
                }
            }

            if (!flag && hist_len < factor_cap) {
                factor_hist[hist_len++] = candidate;
            }
        }
    }

    return hist_len;
}

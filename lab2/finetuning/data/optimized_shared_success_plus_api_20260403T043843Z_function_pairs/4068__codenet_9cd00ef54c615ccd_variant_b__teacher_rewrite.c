/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4068
 * Dataset record id: teacher::codenet_9cd00ef54c615ccd_variant_b::grounded_direct_v1
 * sample_id: codenet_9cd00ef54c615ccd_variant_b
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
int compute_neighborhood_digit_paths(const int *src, int rows, int cols, int src_stride,
                                     int depth, unsigned long long *dst, int dst_stride) {
    if (src == 0 || dst == 0) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || depth < 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols) {
        return -1;
    }

    unsigned long long prev[256];
    unsigned long long curr[256];

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int target = 0;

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

                            int v = src[rr * src_stride + cc];
                            if (v > 0) {
                                target += v;
                                if (target > 255) {
                                    target = 255;
                                }
                            }
                        }
                    }

                    for (int n = 0; n <= target; ++n) {
                        prev[n] = 0ULL;
                    }
                    prev[0] = 1ULL;

                    for (int step = 0; step < depth; ++step) {
                        for (int n = 0; n <= target; ++n) {
                            unsigned long long ret = 0ULL;
                            for (int i = 0; i < 10 && i <= n; ++i) {
                                ret += prev[n - i];
                            }
                            curr[n] = ret;
                        }
                        for (int n = 0; n <= target; ++n) {
                            prev[n] = curr[n];
                        }
                    }

                    dst[r * dst_stride + c] = prev[target];
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_neighborhood_digit_paths(const int *src, int rows, int cols, int src_stride, int depth,
                                    unsigned long long *dst, int dst_stride)
{
    if (src == 0 || dst == 0) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || depth < 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols) {
        return -1;
    }

    unsigned long long buf0[256];
    unsigned long long buf1[256];
    unsigned long long *prev = buf0;
    unsigned long long *curr = buf1;

    {
        int i = 0;
        while (i < 256) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(256 - i));
            vuint64m1_t vz = __riscv_vmv_v_x_u64m1(0, vl);
            __riscv_vse64_v_u64m1((uint64_t *)(prev + i), vz, vl);
            i += (int)vl;
        }
    }
    prev[0] = 1ULL;

    for (int step = 0; step < depth; ++step) {
        for (int n = 0; n <= 8; ++n) {
            unsigned long long ret = 0ULL;
            for (int i = 0; i < 10 && i <= n; ++i) {
                ret += prev[n - i];
            }
            curr[n] = ret;
        }

        int n = 9;
        while (n < 256) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(256 - n));

            vuint64m1_t acc = __riscv_vmv_v_x_u64m1(0, vl);
            vuint64m1_t v0 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 0), vl);
            vuint64m1_t v1 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 1), vl);
            vuint64m1_t v2 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 2), vl);
            vuint64m1_t v3 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 3), vl);
            vuint64m1_t v4 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 4), vl);
            vuint64m1_t v5 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 5), vl);
            vuint64m1_t v6 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 6), vl);
            vuint64m1_t v7 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 7), vl);
            vuint64m1_t v8 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 8), vl);
            vuint64m1_t v9 = __riscv_vle64_v_u64m1((const uint64_t *)(prev + n - 9), vl);

            acc = __riscv_vadd_vv_u64m1(acc, v0, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v1, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v2, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v3, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v4, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v5, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v6, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v7, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v8, vl);
            acc = __riscv_vadd_vv_u64m1(acc, v9, vl);

            __riscv_vse64_v_u64m1((uint64_t *)(curr + n), acc, vl);
            n += (int)vl;
        }

        unsigned long long *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int target = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const int *src_row = src + (ptrdiff_t)rr * (ptrdiff_t)src_stride;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            int v = src_row[cc];
                            if (v > 0) {
                                target += v;
                                if (target > 255) {
                                    target = 255;
                                }
                            }
                        }
                    }

                    dst[(ptrdiff_t)r * (ptrdiff_t)dst_stride + c] = prev[target];
                }
            }
        }
    }

    return 0;
}

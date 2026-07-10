/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2991
 * Dataset record id: teacher::codenet_6ef167e3c12641ad_variant_b::grounded_direct_v1
 * sample_id: codenet_6ef167e3c12641ad_variant_b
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
int block_neighborhood_peak(const int *matrix, int rows, int cols, int stride, int radius, int bucket_count, int *bucket_hist)
{
    if (!matrix || !bucket_hist || rows <= 0 || cols <= 0 || stride < cols || radius < 0 || bucket_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bucket_count; ++i) {
        bucket_hist[i] = 0;
    }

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
                int r0 = r - radius;
                int r1 = r + radius;
                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }

                for (int c = bc; c < c_end; ++c) {
                    int c0 = c - radius;
                    int c1 = c + radius;
                    if (c0 < 0) {
                        c0 = 0;
                    }
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }

                    long long sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = matrix + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                        }
                    }

                    if (sum < 0) {
                        sum = -sum;
                    }

                    {
                        int bucket = (int)(sum % bucket_count);
                        ++bucket_hist[bucket];
                    }
                }
            }
        }
    }

    int max_count = bucket_hist[0];
    for (int i = 1; i < bucket_count; ++i) {
        if (bucket_hist[i] > max_count) {
            max_count = bucket_hist[i];
        }
    }

    return max_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_peak(const int *matrix, int rows, int cols, int stride, int radius, int bucket_count, int *bucket_hist)
{
    if (!matrix || !bucket_hist || rows <= 0 || cols <= 0 || stride < cols || radius < 0 || bucket_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bucket_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_count - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(bucket_hist + i, vzero, vl);
        i += (int)vl;
    }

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
                int r0 = r - radius;
                int r1 = r + radius;
                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }

                for (int c = bc; c < c_end; ++c) {
                    int c0 = c - radius;
                    int c1 = c + radius;
                    if (c0 < 0) {
                        c0 = 0;
                    }
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }

                    size_t vlmax = __riscv_vsetvl_e64m2((size_t)(c1 - c0 + 1));
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = matrix + rr * stride;
                        int cc = c0;
                        while (cc <= c1) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - cc + 1));
                            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + cc), vl);
                            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                            cc += (int)vl;
                        }
                    }

                    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
                    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
                    if (sum < 0) {
                        sum = -sum;
                    }

                    {
                        int bucket = (int)(sum % bucket_count);
                        ++bucket_hist[bucket];
                    }
                }
            }
        }
    }

    int max_count = bucket_hist[0];
    for (int i = 1; i < bucket_count; ++i) {
        if (bucket_hist[i] > max_count) {
            max_count = bucket_hist[i];
        }
    }

    return max_count;
}

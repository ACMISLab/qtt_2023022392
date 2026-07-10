/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0380
 * Dataset record id: teacher::codenet_0691ea957244fa56_variant_b::grounded_direct_v1
 * sample_id: codenet_0691ea957244fa56_variant_b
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
void fuse_neighborhood_sync(const int *a, const int *b, int *out, int rows, int cols, int stride)
{
    if (!a || !b || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            out[i * stride + j] = 0;
            j++;
        }
        i++;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    i = 1;
    while (i < rows - 1) {
        int j = 1;
        while (j < cols - 1) {
            int idx = i * stride + j;
            int north = idx - stride;
            int south = idx + stride;

            int sum_a = a[north - 1] + a[north] + a[north + 1]
                      + a[idx - 1] + a[idx] + a[idx + 1]
                      + a[south - 1] + a[south] + a[south + 1];

            int cross_b = b[north] + b[idx - 1] + b[idx] + b[idx + 1] + b[south];

            if (sum_a < 0) {
                sum_a = -sum_a;
            }
            if (cross_b < 0) {
                cross_b = -cross_b;
            }

            sum_a += 1;
            cross_b += 1;

            int acc_a = sum_a;
            int acc_b = cross_b;
            int iter = 0;

            while (acc_a != acc_b && iter < 2048) {
                while (acc_a < acc_b && iter < 2048) {
                    acc_a += sum_a;
                    iter++;
                }
                while (acc_b < acc_a && iter < 2048) {
                    acc_b += cross_b;
                    iter++;
                }
            }

            out[idx] = (iter < 2048) ? acc_a : (acc_a + acc_b);
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fuse_neighborhood_sync(const int *a, const int *b, int *out, int rows, int cols, int stride)
{
    if (!a || !b || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out + base + j, vz, vl);
            j += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int i = 1; i < rows - 1; ++i) {
        const int *a_prev = a + (i - 1) * stride;
        const int *a_cur = a + i * stride;
        const int *a_next = a + (i + 1) * stride;
        const int *b_prev = b + (i - 1) * stride;
        const int *b_cur = b + i * stride;
        const int *b_next = b + (i + 1) * stride;
        int *out_row = out + i * stride;

        for (int j = 1; j < cols - 1; ++j) {
            int sum_a = a_prev[j - 1] + a_prev[j] + a_prev[j + 1]
                      + a_cur[j - 1] + a_cur[j] + a_cur[j + 1]
                      + a_next[j - 1] + a_next[j] + a_next[j + 1];

            int cross_b = b_prev[j] + b_cur[j - 1] + b_cur[j] + b_cur[j + 1] + b_next[j];

            if (sum_a < 0) {
                sum_a = -sum_a;
            }
            if (cross_b < 0) {
                cross_b = -cross_b;
            }

            sum_a += 1;
            cross_b += 1;

            int acc_a = sum_a;
            int acc_b = cross_b;
            int iter = 0;

            while (acc_a != acc_b && iter < 2048) {
                int remaining = 2048 - iter;
                if (acc_a < acc_b) {
                    long long diff = (long long)acc_b - (long long)acc_a;
                    int t = (int)((diff + (long long)sum_a - 1LL) / (long long)sum_a);
                    if (t > remaining) {
                        t = remaining;
                    }
                    acc_a = (int)((long long)acc_a + (long long)t * (long long)sum_a);
                    iter += t;
                } else {
                    long long diff = (long long)acc_a - (long long)acc_b;
                    int t = (int)((diff + (long long)cross_b - 1LL) / (long long)cross_b);
                    if (t > remaining) {
                        t = remaining;
                    }
                    acc_b = (int)((long long)acc_b + (long long)t * (long long)cross_b);
                    iter += t;
                }
            }

            out_row[j] = (iter < 2048) ? acc_a : (acc_a + acc_b);
        }
    }
}

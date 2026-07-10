/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2808
 * Dataset record id: teacher::codenet_673dabde00850453_variant_b::grounded_direct_v1
 * sample_id: codenet_673dabde00850453_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
double compute_blocked_grid_tat(const int *arrival,
                                const int *service,
                                int rows,
                                int cols,
                                int block_size,
                                int *completion,
                                int *turnaround)
{
    if (arrival == 0 || service == 0 || completion == 0 || turnaround == 0 || rows <= 0 || cols <= 0) {
        return 0.0;
    }

    if (block_size <= 0) {
        block_size = 8;
    }

    long long total_tat = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_stop = br + block_size;
        if (r_stop > rows) {
            r_stop = rows;
        }

        while (bc < cols) {
            int c_stop = bc + block_size;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop) {
                int c = bc;
                while (c < c_stop) {
                    int idx = r * cols + c;
                    int pred = 0;

                    if (r > 0) {
                        pred = completion[idx - cols];
                    }
                    if (c > 0 && completion[idx - 1] > pred) {
                        pred = completion[idx - 1];
                    }

                    int start = pred;
                    if (arrival[idx] > start) {
                        start = arrival[idx];
                    }

                    completion[idx] = start + service[idx];
                    turnaround[idx] = completion[idx] - arrival[idx];
                    total_tat += (long long)turnaround[idx];
                    c++;
                }
                r++;
            }
            bc += block_size;
        }
        br += block_size;
    }

    return (double)total_tat / (double)((long long)rows * (long long)cols);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double compute_blocked_grid_tat(const int *arrival,
                                const int *service,
                                int rows,
                                int cols,
                                int block_size,
                                int *completion,
                                int *turnaround)
{
    if (arrival == 0 || service == 0 || completion == 0 || turnaround == 0 || rows <= 0 || cols <= 0) {
        return 0.0;
    }

    if (block_size <= 0) {
        block_size = 8;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_stop = br + block_size;
        if (r_stop > rows) {
            r_stop = rows;
        }

        while (bc < cols) {
            int c_stop = bc + block_size;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop) {
                int c = bc;
                while (c < c_stop) {
                    int idx = r * cols + c;
                    int pred = 0;

                    if (r > 0) {
                        pred = completion[idx - cols];
                    }
                    if (c > 0 && completion[idx - 1] > pred) {
                        pred = completion[idx - 1];
                    }

                    int start = pred;
                    if (arrival[idx] > start) {
                        start = arrival[idx];
                    }

                    completion[idx] = start + service[idx];
                    turnaround[idx] = completion[idx] - arrival[idx];
                    c++;
                }
                r++;
            }
            bc += block_size;
        }
        br += block_size;
    }

    long long total_elems = (long long)rows * (long long)cols;
    const size_t n = (size_t)total_elems;

    size_t i = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1(n);
    vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t vtat = __riscv_vle32_v_i32m1((const int32_t *)(turnaround + i), vl);
        vfloat64m2_t vtat_d = __riscv_vfwcvt_f_x_v_f64m2(vtat, vl);
        vsum = __riscv_vfadd_vv_f64m2(vsum, vtat_d, vl);
        i += vl;
    }

    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t v_red = __riscv_vfredusum_vs_f64m2_f64m1(vsum, v0, vlmax);
    double total = __riscv_vfmv_f_s_f64m1_f64(v_red);

    return total / (double)total_elems;
}

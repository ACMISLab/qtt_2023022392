/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1959
 * Dataset record id: teacher::codenet_46c9068c4f4bfb63_variant_b::grounded_direct_v1
 * sample_id: codenet_46c9068c4f4bfb63_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int find_in_sorted_rows_and_sum_neighbors(const int *matrix, int rows, int cols, int target, int *neighbor_sum)
{
    if (neighbor_sum) {
        *neighbor_sum = 0;
    }
    if (!matrix || !neighbor_sum || rows <= 0 || cols <= 0) {
        return -1;
    }

    int step = 1;
    while ((step + 1) <= cols / (step + 1)) {
        step++;
    }

    int r = 0;
    while (r < rows) {
        const int *row = matrix + r * cols;
        int prev = 0;
        int bound = step;
        if (bound > cols) {
            bound = cols;
        }

        while (bound > 0 && row[bound - 1] < target) {
            prev = bound;
            bound += step;
            if (prev >= cols) {
                break;
            }
            if (bound > cols) {
                bound = cols;
            }
        }

        if (prev < cols) {
            int c = prev;
            while (c < bound && row[c] < target) {
                c++;
            }

            if (c < cols && c < bound && row[c] == target) {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (cc >= 0 && cc < cols) {
                                sum += matrix[rr * cols + cc];
                            }
                            cc++;
                        }
                    }
                    rr++;
                }

                *neighbor_sum = sum;
                {
                    long long pos = (long long)r * (long long)cols + (long long)c;
                    if (pos > 2147483647LL) {
                        return -1;
                    }
                    return (int)pos;
                }
            }
        }

        r++;
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_in_sorted_rows_and_sum_neighbors(const int *matrix, int rows, int cols, int target, int *neighbor_sum)
{
    if (neighbor_sum) {
        *neighbor_sum = 0;
    }
    if (!matrix || !neighbor_sum || rows <= 0 || cols <= 0) {
        return -1;
    }

    int step = 1;
    while ((step + 1) <= cols / (step + 1)) {
        step++;
    }

    int r = 0;
    while (r < rows) {
        const int *row = matrix + r * cols;
        int prev = 0;
        int bound = step;
        if (bound > cols) {
            bound = cols;
        }

        while (bound > 0 && row[bound - 1] < target) {
            prev = bound;
            bound += step;
            if (prev >= cols) {
                break;
            }
            if (bound > cols) {
                bound = cols;
            }
        }

        if (prev < cols) {
            int c = prev;

            while (c < bound) {
                int remaining = bound - c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                vint32m1_t vtarget = __riscv_vmv_v_x_i32m1(target, vl);
                vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(v, vtarget, vl);
                vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);
                long first = __riscv_vfirst_m_b32(m_ge, vl);
                if (first >= 0) {
                    c += (int)first;
                    break;
                }
                c += (int)vl;
            }

            if (c < cols && c < bound && row[c] == target) {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (cc >= 0 && cc < cols) {
                                sum += matrix[rr * cols + cc];
                            }
                            cc++;
                        }
                    }
                    rr++;
                }

                *neighbor_sum = sum;
                {
                    long long pos = (long long)r * (long long)cols + (long long)c;
                    if (pos > 2147483647LL) {
                        return -1;
                    }
                    return (int)pos;
                }
            }
        }

        r++;
    }

    return -1;
}

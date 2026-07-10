/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6883
 * Dataset record id: teacher::codenet_74a7142737478a5a_variant_b::grounded_direct_v1
 * sample_id: codenet_74a7142737478a5a_variant_b
 * split: val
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
int find_min_neighborhood_divisor(const int *matrix, int rows, int cols, int radius, long long threshold) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0 || threshold < 0) {
        return -1;
    }

    long long cell_count = (long long)rows * (long long)cols;
    long long i = 0;
    long long total_positive = 0;
    while (i < cell_count) {
        if (matrix[i] > 0) {
            total_positive += matrix[i];
        }
        i++;
    }

    if (total_positive == 0) {
        return 1;
    }

    int left = 1;
    int right = total_positive > 2147483647LL ? 2147483647 : (int)total_positive;
    int answer = -1;

    while (left <= right) {
        int middle = left + (right - left) / 2;
        long long parts = 0;
        int r = 0;

        while (r < rows) {
            int c = 0;
            while (c < cols) {
                long long neighborhood_sum = 0;
                int rr = r - radius;
                while (rr <= r + radius) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - radius;
                        while (cc <= c + radius) {
                            if (cc >= 0 && cc < cols) {
                                int v = matrix[rr * cols + cc];
                                if (v > 0) {
                                    neighborhood_sum += v;
                                }
                            }
                            cc++;
                        }
                    }
                    rr++;
                }

                if (neighborhood_sum > 0) {
                    parts += (neighborhood_sum + middle - 1) / middle;
                }
                if (parts > threshold) {
                    break;
                }
                c++;
            }
            if (parts > threshold) {
                break;
            }
            r++;
        }

        if (parts <= threshold) {
            answer = middle;
            right = middle - 1;
        } else {
            left = middle + 1;
        }
    }

    return answer;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_neighborhood_divisor(const int *matrix, int rows, int cols, int radius, long long threshold)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0 || threshold < 0) {
        return -1;
    }

    long long cell_count_ll = (long long)rows * (long long)cols;
    if (cell_count_ll <= 0) {
        return -1;
    }
    unsigned long long cell_count = (unsigned long long)cell_count_ll;

    extern void *malloc(unsigned long);
    extern void free(void *);

    unsigned long long prefix_cols = (unsigned long long)cols + 1ULL;
    unsigned long long prefix_rows = (unsigned long long)rows + 1ULL;
    unsigned long long prefix_count = prefix_cols * prefix_rows;

    unsigned long long *prefix = (unsigned long long *)malloc(prefix_count * (unsigned long)sizeof(unsigned long long));
    unsigned long long *neigh = (unsigned long long *)malloc(cell_count * (unsigned long)sizeof(unsigned long long));

    if (!prefix || !neigh) {
        if (prefix) {
            free(prefix);
        }
        if (neigh) {
            free(neigh);
        }

        long long total_positive = 0;
        for (long long i = 0; i < (long long)cell_count; ++i) {
            int v = matrix[i];
            if (v > 0) {
                total_positive += (long long)v;
            }
        }
        if (total_positive == 0) {
            return 1;
        }

        int left = 1;
        int right = total_positive > 2147483647LL ? 2147483647 : (int)total_positive;
        int answer = -1;

        while (left <= right) {
            int middle = left + (right - left) / 2;
            long long parts = 0;
            for (int r = 0; r < rows && parts <= threshold; ++r) {
                for (int c = 0; c < cols && parts <= threshold; ++c) {
                    long long neighborhood_sum = 0;
                    for (int rr = r - radius; rr <= r + radius; ++rr) {
                        if ((unsigned)rr < (unsigned)rows) {
                            for (int cc = c - radius; cc <= c + radius; ++cc) {
                                if ((unsigned)cc < (unsigned)cols) {
                                    int v = matrix[(long long)rr * cols + cc];
                                    if (v > 0) {
                                        neighborhood_sum += v;
                                    }
                                }
                            }
                        }
                    }
                    if (neighborhood_sum > 0) {
                        parts += (neighborhood_sum + middle - 1) / middle;
                    }
                }
            }

            if (parts <= threshold) {
                answer = middle;
                right = middle - 1;
            } else {
                left = middle + 1;
            }
        }

        return answer;
    }

    for (unsigned long long i = 0; i < prefix_count; ++i) {
        prefix[i] = 0ULL;
    }

    for (int r = 0; r < rows; ++r) {
        unsigned long long row_run = 0ULL;
        unsigned long long base_prev = (unsigned long long)r * prefix_cols;
        unsigned long long base_cur = (unsigned long long)(r + 1) * prefix_cols;
        const int *row = matrix + (long long)r * cols;
        for (int c = 0; c < cols; ++c) {
            int v = row[c];
            if (v > 0) {
                row_run += (unsigned long long)(unsigned int)v;
            }
            prefix[base_cur + (unsigned long long)(c + 1)] = prefix[base_prev + (unsigned long long)(c + 1)] + row_run;
        }
    }

    unsigned long long total_positive_u = prefix[(unsigned long long)rows * prefix_cols + (unsigned long long)cols];
    if (total_positive_u == 0ULL) {
        free(prefix);
        free(neigh);
        return 1;
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        unsigned long long pr0 = (unsigned long long)r0;
        unsigned long long pr1 = (unsigned long long)(r1 + 1);

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            unsigned long long pc0 = (unsigned long long)c0;
            unsigned long long pc1 = (unsigned long long)(c1 + 1);

            unsigned long long A = prefix[pr1 * prefix_cols + pc1];
            unsigned long long B = prefix[pr0 * prefix_cols + pc1];
            unsigned long long C = prefix[pr1 * prefix_cols + pc0];
            unsigned long long D = prefix[pr0 * prefix_cols + pc0];
            unsigned long long s = (A - B) - (C - D);

            neigh[(unsigned long long)r * (unsigned long long)cols + (unsigned long long)c] = s;
        }
    }

    int left = 1;
    int right = total_positive_u > 2147483647ULL ? 2147483647 : (int)total_positive_u;
    int answer = -1;

    while (left <= right) {
        int middle = left + (right - left) / 2;
        unsigned long long parts_u = 0ULL;

        size_t n = (size_t)cell_count;
        size_t vl = __riscv_vsetvl_e64m1(n);
        size_t vec_end = (vl == 0) ? 0 : (n / vl) * vl;

        if (vec_end) {
            vuint64m1_t vsum = __riscv_vmv_v_x_u64m1(0ULL, vl);
            unsigned long long mid_u = (unsigned long long)(unsigned int)middle;
            unsigned long long add_u = mid_u - 1ULL;

            for (size_t i = 0; i < vec_end; i += vl) {
                vuint64m1_t v = __riscv_vle64_v_u64m1((const uint64_t *)(neigh + i), vl);
                vuint64m1_t vnum = __riscv_vadd_vx_u64m1(v, add_u, vl);
                vuint64m1_t vq = __riscv_vdivu_vx_u64m1(vnum, mid_u, vl);
                vsum = __riscv_vadd_vv_u64m1(vsum, vq, vl);
            }

            vuint64m1_t v0 = __riscv_vmv_v_x_u64m1(0ULL, vl);
            vuint64m1_t r = __riscv_vredsum_vs_u64m1_u64m1(vsum, v0, vl);
            parts_u = __riscv_vmv_x_s_u64m1_u64(r);
        }

        for (size_t i = vec_end; i < n; ++i) {
            unsigned long long s = neigh[i];
            if (s) {
                parts_u += (s + (unsigned long long)middle - 1ULL) / (unsigned long long)middle;
            }
        }

        if (parts_u <= (unsigned long long)threshold) {
            answer = middle;
            right = middle - 1;
        } else {
            left = middle + 1;
        }
    }

    free(prefix);
    free(neigh);
    return answer;
}

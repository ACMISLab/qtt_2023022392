/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3493
 * Dataset record id: teacher::codenet_84cb5796ebae3480_variant_b::grounded_direct_v1
 * sample_id: codenet_84cb5796ebae3480_variant_b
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
int find_block_by_context(const int *matrix, int rows, int cols,
                          const int *pattern, int p_rows, int p_cols,
                          int *overlap)
{
    int i, j, r;
    int best_index = -1;
    long long best_border = 0;
    int has_best = 0;

    if (!matrix || !pattern || !overlap) return -1;
    if (rows <= 0 || cols <= 0 || p_rows <= 0 || p_cols <= 0) return -1;
    if (p_rows > rows || p_cols > cols) return -1;

    overlap[0] = 0;
    i = 1;
    j = 0;
    while (i < p_cols) {
        if (pattern[i] == pattern[j]) {
            j++;
            overlap[i] = j;
            i++;
        } else if (j > 0) {
            j = overlap[j - 1];
        } else {
            overlap[i] = 0;
            i++;
        }
    }

    r = 0;
    while (r <= rows - p_rows) {
        int c = 0;
        int k = 0;

        while (c < cols) {
            if (matrix[r * cols + c] == pattern[k]) {
                c++;
                k++;
            }

            if (k == p_cols) {
                int start_col = c - k;
                int matched = 1;
                int rr = 1;

                while (rr < p_rows && matched) {
                    int cc = 0;
                    while (cc < p_cols) {
                        if (matrix[(r + rr) * cols + (start_col + cc)] != pattern[rr * p_cols + cc]) {
                            matched = 0;
                            break;
                        }
                        cc++;
                    }
                    rr++;
                }

                if (matched) {
                    long long border_sum = 0;
                    int left = start_col - 1;
                    int right = start_col + p_cols;
                    int top = r - 1;
                    int bottom = r + p_rows;
                    int cc;

                    if (top >= 0) {
                        cc = left;
                        while (cc <= right) {
                            if (cc >= 0 && cc < cols) {
                                border_sum += matrix[top * cols + cc];
                            }
                            cc++;
                        }
                    }

                    if (bottom < rows) {
                        cc = left;
                        while (cc <= right) {
                            if (cc >= 0 && cc < cols) {
                                border_sum += matrix[bottom * cols + cc];
                            }
                            cc++;
                        }
                    }

                    rr = r;
                    while (rr < r + p_rows) {
                        if (left >= 0) border_sum += matrix[rr * cols + left];
                        if (right < cols) border_sum += matrix[rr * cols + right];
                        rr++;
                    }

                    if (!has_best || border_sum > best_border) {
                        best_border = border_sum;
                        best_index = r * cols + start_col;
                        has_best = 1;
                    }
                }

                k = overlap[k - 1];
            } else if (c < cols && pattern[k] != matrix[r * cols + c]) {
                if (k > 0) {
                    k = overlap[k - 1];
                } else {
                    c++;
                }
            }
        }

        r++;
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_block_by_context(const int *matrix, int rows, int cols, const int *pattern, int p_rows, int p_cols, int *overlap)
{
    int i, j, r;
    int best_index = -1;
    long long best_border = 0;
    int has_best = 0;

    if (!matrix || !pattern || !overlap) return -1;
    if (rows <= 0 || cols <= 0 || p_rows <= 0 || p_cols <= 0) return -1;
    if (p_rows > rows || p_cols > cols) return -1;

    overlap[0] = 0;
    i = 1;
    j = 0;
    while (i < p_cols) {
        if (pattern[i] == pattern[j]) {
            j++;
            overlap[i] = j;
            i++;
        } else if (j > 0) {
            j = overlap[j - 1];
        } else {
            overlap[i] = 0;
            i++;
        }
    }

    r = 0;
    while (r <= rows - p_rows) {
        int c = 0;
        int k = 0;

        while (c < cols) {
            if (matrix[r * cols + c] == pattern[k]) {
                c++;
                k++;
            }

            if (k == p_cols) {
                int start_col = c - k;
                int matched = 1;
                int rr = 1;

                while (rr < p_rows && matched) {
                    const int *mrow = matrix + (r + rr) * cols + start_col;
                    const int *prow = pattern + rr * p_cols;
                    int cc = 0;

                    while (cc < p_cols) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(p_cols - cc));
                        vint32m1_t vm = __riscv_vle32_v_i32m1(mrow + cc, vl);
                        vint32m1_t vp = __riscv_vle32_v_i32m1(prow + cc, vl);
                        vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vm, vp, vl);
                        if (__riscv_vfirst_m_b32(mm, vl) >= 0) {
                            matched = 0;
                            break;
                        }

                        if (!matched) break;
                        cc += (int)vl;
                    }

                    rr++;
                }

                if (matched) {
                    long long border_sum = 0;
                    int left = start_col - 1;
                    int right = start_col + p_cols;
                    int top = r - 1;
                    int bottom = r + p_rows;
                    int cc2;

                    if (top >= 0) {
                        cc2 = left;
                        while (cc2 <= right) {
                            if (cc2 >= 0 && cc2 < cols) {
                                border_sum += matrix[top * cols + cc2];
                            }
                            cc2++;
                        }
                    }

                    if (bottom < rows) {
                        cc2 = left;
                        while (cc2 <= right) {
                            if (cc2 >= 0 && cc2 < cols) {
                                border_sum += matrix[bottom * cols + cc2];
                            }
                            cc2++;
                        }
                    }

                    rr = r;
                    while (rr < r + p_rows) {
                        if (left >= 0) border_sum += matrix[rr * cols + left];
                        if (right < cols) border_sum += matrix[rr * cols + right];
                        rr++;
                    }

                    if (!has_best || border_sum > best_border) {
                        best_border = border_sum;
                        best_index = r * cols + start_col;
                        has_best = 1;
                    }
                }

                k = overlap[k - 1];
            } else if (c < cols && pattern[k] != matrix[r * cols + c]) {
                if (k > 0) {
                    k = overlap[k - 1];
                } else {
                    c++;
                }
            }
        }

        r++;
    }

    return best_index;
}

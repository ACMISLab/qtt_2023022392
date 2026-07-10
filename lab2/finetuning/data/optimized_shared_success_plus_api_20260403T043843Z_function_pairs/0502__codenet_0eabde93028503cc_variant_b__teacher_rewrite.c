/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0502
 * Dataset record id: teacher::codenet_0eabde93028503cc_variant_b::grounded_direct_v1
 * sample_id: codenet_0eabde93028503cc_variant_b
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
void merge_rowwise_with_vertical_neighbor(int rows, int cols,
                                          const int left[rows][cols],
                                          const int right[rows][cols],
                                          int merged[rows][2 * cols]) {
    int r = 0;
    while (r < rows) {
        int i = 0;
        int j = 0;
        int k = 0;

        while (i < cols && j < cols) {
            int pick_left = (left[r][i] <= right[r][j]);
            int c = pick_left ? i : j;
            int v = pick_left ? left[r][i] : right[r][j];

            int up = (r > 0) ? (pick_left ? left[r - 1][c] : right[r - 1][c]) : v;
            int down = (r + 1 < rows) ? (pick_left ? left[r + 1][c] : right[r + 1][c]) : v;

            merged[r][k] = v + (up + down + v) / 6;

            if (pick_left) {
                i++;
            } else {
                j++;
            }
            k++;
        }

        while (i < cols) {
            int v = left[r][i];
            int up = (r > 0) ? left[r - 1][i] : v;
            int down = (r + 1 < rows) ? left[r + 1][i] : v;
            merged[r][k] = v + (up + down) / 8;
            i++;
            k++;
        }

        while (j < cols) {
            int v = right[r][j];
            int up = (r > 0) ? right[r - 1][j] : v;
            int down = (r + 1 < rows) ? right[r + 1][j] : v;
            merged[r][k] = v + (up + down) / 8;
            j++;
            k++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_rowwise_with_vertical_neighbor(int rows, int cols, const int left[rows][cols], const int right[rows][cols], int merged[rows][2 * cols])
{
    int r = 0;
    while (r < rows) {
        const int *left_row = &left[r][0];
        const int *right_row = &right[r][0];
        const int *left_up = (r > 0) ? &left[r - 1][0] : 0;
        const int *right_up = (r > 0) ? &right[r - 1][0] : 0;
        const int *left_down = (r + 1 < rows) ? &left[r + 1][0] : 0;
        const int *right_down = (r + 1 < rows) ? &right[r + 1][0] : 0;
        int *out_row = &merged[r][0];

        int i = 0;
        int j = 0;
        int k = 0;

        while (i < cols && j < cols) {
            if (left_row[i] <= right_row[j]) {
                int start = i;
                int pivot = right_row[j];
                while (i < cols && left_row[i] <= pivot) {
                    i++;
                }
                int run_len = i - start;
                int done = 0;
                while (done < run_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(run_len - done));
                    vint32m1_t v = __riscv_vle32_v_i32m1(left_row + start + done, vl);
                    vint32m1_t sum;

                    if (left_up && left_down) {
                        vint32m1_t upv = __riscv_vle32_v_i32m1(left_up + start + done, vl);
                        vint32m1_t dnv = __riscv_vle32_v_i32m1(left_down + start + done, vl);
                        sum = __riscv_vadd_vv_i32m1(upv, dnv, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                    } else if (left_up) {
                        vint32m1_t upv = __riscv_vle32_v_i32m1(left_up + start + done, vl);
                        vint32m1_t vv = __riscv_vadd_vv_i32m1(v, v, vl);
                        sum = __riscv_vadd_vv_i32m1(upv, vv, vl);
                    } else if (left_down) {
                        vint32m1_t dnv = __riscv_vle32_v_i32m1(left_down + start + done, vl);
                        vint32m1_t vv = __riscv_vadd_vv_i32m1(v, v, vl);
                        sum = __riscv_vadd_vv_i32m1(vv, dnv, vl);
                    } else {
                        vint32m1_t vv = __riscv_vadd_vv_i32m1(v, v, vl);
                        sum = __riscv_vadd_vv_i32m1(vv, v, vl);
                    }

                    vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 6, vl);
                    vint32m1_t outv = __riscv_vadd_vv_i32m1(v, avg, vl);
                    __riscv_vse32_v_i32m1(out_row + k + done, outv, vl);
                    done += (int)vl;
                }
                k += run_len;
            } else {
                int start = j;
                int pivot = left_row[i];
                while (j < cols && pivot > right_row[j]) {
                    j++;
                }
                int run_len = j - start;
                int done = 0;
                while (done < run_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(run_len - done));
                    vint32m1_t v = __riscv_vle32_v_i32m1(right_row + start + done, vl);
                    vint32m1_t sum;

                    if (right_up && right_down) {
                        vint32m1_t upv = __riscv_vle32_v_i32m1(right_up + start + done, vl);
                        vint32m1_t dnv = __riscv_vle32_v_i32m1(right_down + start + done, vl);
                        sum = __riscv_vadd_vv_i32m1(upv, dnv, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                    } else if (right_up) {
                        vint32m1_t upv = __riscv_vle32_v_i32m1(right_up + start + done, vl);
                        vint32m1_t vv = __riscv_vadd_vv_i32m1(v, v, vl);
                        sum = __riscv_vadd_vv_i32m1(upv, vv, vl);
                    } else if (right_down) {
                        vint32m1_t dnv = __riscv_vle32_v_i32m1(right_down + start + done, vl);
                        vint32m1_t vv = __riscv_vadd_vv_i32m1(v, v, vl);
                        sum = __riscv_vadd_vv_i32m1(vv, dnv, vl);
                    } else {
                        vint32m1_t vv = __riscv_vadd_vv_i32m1(v, v, vl);
                        sum = __riscv_vadd_vv_i32m1(vv, v, vl);
                    }

                    vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 6, vl);
                    vint32m1_t outv = __riscv_vadd_vv_i32m1(v, avg, vl);
                    __riscv_vse32_v_i32m1(out_row + k + done, outv, vl);
                    done += (int)vl;
                }
                k += run_len;
            }
        }

        while (i < cols) {
            int start = i;
            int run_len = cols - i;
            int done = 0;
            while (done < run_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run_len - done));
                vint32m1_t v = __riscv_vle32_v_i32m1(left_row + start + done, vl);
                vint32m1_t sum_ud;

                if (left_up && left_down) {
                    vint32m1_t upv = __riscv_vle32_v_i32m1(left_up + start + done, vl);
                    vint32m1_t dnv = __riscv_vle32_v_i32m1(left_down + start + done, vl);
                    sum_ud = __riscv_vadd_vv_i32m1(upv, dnv, vl);
                } else if (left_up) {
                    vint32m1_t upv = __riscv_vle32_v_i32m1(left_up + start + done, vl);
                    sum_ud = __riscv_vadd_vv_i32m1(upv, v, vl);
                } else if (left_down) {
                    vint32m1_t dnv = __riscv_vle32_v_i32m1(left_down + start + done, vl);
                    sum_ud = __riscv_vadd_vv_i32m1(v, dnv, vl);
                } else {
                    sum_ud = __riscv_vadd_vv_i32m1(v, v, vl);
                }

                vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum_ud, 8, vl);
                vint32m1_t outv = __riscv_vadd_vv_i32m1(v, avg, vl);
                __riscv_vse32_v_i32m1(out_row + k + done, outv, vl);
                done += (int)vl;
            }
            i = cols;
            k += run_len;
        }

        while (j < cols) {
            int start = j;
            int run_len = cols - j;
            int done = 0;
            while (done < run_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run_len - done));
                vint32m1_t v = __riscv_vle32_v_i32m1(right_row + start + done, vl);
                vint32m1_t sum_ud;

                if (right_up && right_down) {
                    vint32m1_t upv = __riscv_vle32_v_i32m1(right_up + start + done, vl);
                    vint32m1_t dnv = __riscv_vle32_v_i32m1(right_down + start + done, vl);
                    sum_ud = __riscv_vadd_vv_i32m1(upv, dnv, vl);
                } else if (right_up) {
                    vint32m1_t upv = __riscv_vle32_v_i32m1(right_up + start + done, vl);
                    sum_ud = __riscv_vadd_vv_i32m1(upv, v, vl);
                } else if (right_down) {
                    vint32m1_t dnv = __riscv_vle32_v_i32m1(right_down + start + done, vl);
                    sum_ud = __riscv_vadd_vv_i32m1(v, dnv, vl);
                } else {
                    sum_ud = __riscv_vadd_vv_i32m1(v, v, vl);
                }

                vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum_ud, 8, vl);
                vint32m1_t outv = __riscv_vadd_vv_i32m1(v, avg, vl);
                __riscv_vse32_v_i32m1(out_row + k + done, outv, vl);
                done += (int)vl;
            }
            j = cols;
            k += run_len;
        }

        r++;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3212
 * Dataset record id: teacher::codenet_79ac292942c9be98_variant_b::grounded_direct_v1
 * sample_id: codenet_79ac292942c9be98_variant_b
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
int relink_successor_windows(int rows, int cols, const int *keys, int matrix[rows][cols], int window)
{
    if (rows <= 0 || cols <= 0 || window <= 0 || keys == 0 || matrix == 0) {
        return 0;
    }

    int relinked = 0;
    int r = 0;
    while (r < rows) {
        int succ = -1;
        int i = 0;
        while (i < rows) {
            if (keys[i] > keys[r] && (succ < 0 || keys[i] < keys[succ])) {
                succ = i;
            }
            i++;
        }

        if (succ >= 0) {
            int anchor = 0;
            while (anchor < cols && matrix[succ][anchor] == 0) {
                anchor++;
            }

            if (anchor < cols) {
                int left = anchor - window + 1;
                int right = anchor + window - 1;
                if (left < 0) {
                    left = 0;
                }
                if (right >= cols) {
                    right = cols - 1;
                }

                int c = left;
                while (c <= right) {
                    int sum = 0;
                    int rr = r - 1;
                    if (rr < 0) {
                        rr = 0;
                    }
                    while (rr <= r + 1 && rr < rows) {
                        if (rr != succ) {
                            sum += matrix[rr][c];
                        }
                        rr++;
                    }
                    matrix[succ][c] += sum;
                    c++;
                }
                relinked++;
            }
        }
        r++;
    }

    return relinked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relink_successor_windows(int rows, int cols, const int *keys, int matrix[rows][cols], int window)
{
    if (rows <= 0 || cols <= 0 || window <= 0 || keys == 0 || matrix == 0) {
        return 0;
    }

    int relinked = 0;
    int r = 0;
    while (r < rows) {
        int succ = -1;
        int succ_key = 0;
        const int key_r = keys[r];
        int i = 0;
        while (i < rows) {
            const int key_i = keys[i];
            if (key_i > key_r && (succ < 0 || key_i < succ_key)) {
                succ = i;
                succ_key = key_i;
            }
            i++;
        }

        if (succ >= 0) {
            int anchor = 0;
            while (anchor < cols && matrix[succ][anchor] == 0) {
                anchor++;
            }

            if (anchor < cols) {
                int left = anchor - window + 1;
                int right = anchor + window - 1;
                if (left < 0) {
                    left = 0;
                }
                if (right >= cols) {
                    right = cols - 1;
                }

                int rr_start = r - 1;
                if (rr_start < 0) {
                    rr_start = 0;
                }
                int rr_end = r + 1;
                if (rr_end >= rows) {
                    rr_end = rows - 1;
                }

                int32_t *succ_row = (int32_t *)&matrix[succ][0];
                int c = left;
                while (c <= right) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(right - c + 1));
                    vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                    int rr = rr_start;
                    while (rr <= rr_end) {
                        if (rr != succ) {
                            const int32_t *rr_row = (const int32_t *)&matrix[rr][0];
                            vint32m1_t rv = __riscv_vle32_v_i32m1(rr_row + c, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, rv, vl);
                        }
                        rr++;
                    }

                    vint32m1_t succv = __riscv_vle32_v_i32m1(succ_row + c, vl);
                    succv = __riscv_vadd_vv_i32m1(succv, sumv, vl);
                    __riscv_vse32_v_i32m1(succ_row + c, succv, vl);

                    c += (int)vl;
                }
                relinked++;
            }
        }
        r++;
    }

    return relinked;
}

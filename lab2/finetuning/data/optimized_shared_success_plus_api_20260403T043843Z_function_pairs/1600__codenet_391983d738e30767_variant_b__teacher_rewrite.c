/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1600
 * Dataset record id: teacher::codenet_391983d738e30767_variant_b::grounded_direct_v1
 * sample_id: codenet_391983d738e30767_variant_b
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
int neighborhood_digit_accumulate(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int i = 0;
    int total = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int acc = 0;
            int rr = i - 1;
            while (rr <= i + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = j - 1;
                    while (cc <= j + 1) {
                        if (cc >= 0 && cc < cols) {
                            long long v = input[rr][cc];
                            if (v < 0) {
                                v = -v;
                            }

                            int digits = 1;
                            while (v >= 10) {
                                v /= 10;
                                digits++;
                            }

                            acc += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            output[i][j] = acc;
            total += acc;
            j++;
        }
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_digit_accumulate(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int32_t digits_buf[rows][cols];
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            long long v = (long long)input[i][j];
            if (v < 0) {
                v = -v;
            }
            int d = 1;
            while (v >= 10) {
                v /= 10;
                d++;
            }
            digits_buf[i][j] = (int32_t)d;
        }
    }

    int total = 0;

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                int acc = 0;
                for (int rr = i - 1; rr <= i + 1; rr++) {
                    if (rr < 0 || rr >= rows) continue;
                    for (int cc = j - 1; cc <= j + 1; cc++) {
                        if (cc < 0 || cc >= cols) continue;
                        acc += (int)digits_buf[rr][cc];
                    }
                }
                output[i][j] = acc;
                total += acc;
            }
        }
        return total;
    }

    for (int j = 0; j < cols; j++) {
        int acc0 = 0;
        for (int rr = 0; rr <= 1; rr++) {
            for (int cc = j - 1; cc <= j + 1; cc++) {
                if (cc < 0 || cc >= cols) continue;
                acc0 += (int)digits_buf[rr][cc];
            }
        }
        output[0][j] = acc0;
        total += acc0;

        int acc1 = 0;
        for (int rr = rows - 2; rr <= rows - 1; rr++) {
            for (int cc = j - 1; cc <= j + 1; cc++) {
                if (cc < 0 || cc >= cols) continue;
                acc1 += (int)digits_buf[rr][cc];
            }
        }
        output[rows - 1][j] = acc1;
        total += acc1;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < rows - 1; i++) {
        int acc_l = 0;
        for (int rr = i - 1; rr <= i + 1; rr++) {
            for (int cc = 0; cc <= 1; cc++) {
                acc_l += (int)digits_buf[rr][cc];
            }
        }
        output[i][0] = acc_l;
        total += acc_l;

        int acc_r = 0;
        for (int rr = i - 1; rr <= i + 1; rr++) {
            for (int cc = cols - 2; cc <= cols - 1; cc++) {
                acc_r += (int)digits_buf[rr][cc];
            }
        }
        output[i][cols - 1] = acc_r;
        total += acc_r;

        int j = 1;
        while (j < cols - 1) {
            size_t avl = (size_t)(cols - 1 - j);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            const int32_t *r0 = &digits_buf[i - 1][j - 1];
            const int32_t *r1 = &digits_buf[i - 1][j];
            const int32_t *r2 = &digits_buf[i - 1][j + 1];

            const int32_t *m0 = &digits_buf[i][j - 1];
            const int32_t *m1 = &digits_buf[i][j];
            const int32_t *m2 = &digits_buf[i][j + 1];

            const int32_t *b0 = &digits_buf[i + 1][j - 1];
            const int32_t *b1 = &digits_buf[i + 1][j];
            const int32_t *b2 = &digits_buf[i + 1][j + 1];

            vint32m1_t v_r0 = __riscv_vle32_v_i32m1(r0, vl);
            vint32m1_t v_r1 = __riscv_vle32_v_i32m1(r1, vl);
            vint32m1_t v_r2 = __riscv_vle32_v_i32m1(r2, vl);

            vint32m1_t v_m0 = __riscv_vle32_v_i32m1(m0, vl);
            vint32m1_t v_m1 = __riscv_vle32_v_i32m1(m1, vl);
            vint32m1_t v_m2 = __riscv_vle32_v_i32m1(m2, vl);

            vint32m1_t v_b0 = __riscv_vle32_v_i32m1(b0, vl);
            vint32m1_t v_b1 = __riscv_vle32_v_i32m1(b1, vl);
            vint32m1_t v_b2 = __riscv_vle32_v_i32m1(b2, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(v_r0, v_r1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v_r2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v_m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v_m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v_m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v_b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v_b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v_b2, vl);

            __riscv_vse32_v_i32m1((int32_t *)&output[i][j], sum, vl);
            vtot = __riscv_vadd_vv_i32m1_tu(vtot, vtot, sum, vl);

            j += (int)vl;
        }
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vtot, z, vlmax);
    int32_t interior_sum = 0;
    __riscv_vse32_v_i32m1(&interior_sum, red, 1);
    total += (int)interior_sum;

    return total;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1099
 * Dataset record id: teacher::codenet_270c54ddd390615f_variant_b::grounded_direct_v1
 * sample_id: codenet_270c54ddd390615f_variant_b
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
void insert_last_row_by_row_sum(int rows, int cols, int matrix[rows][cols])
{
    if (rows <= 1 || cols <= 0) {
        return;
    }

    int pos = rows - 1;
    while (pos > 0) {
        long long prev_sum = 0;
        long long curr_sum = 0;
        int c = 0;

        while (c < cols) {
            prev_sum += matrix[pos - 1][c];
            curr_sum += matrix[pos][c];
            c++;
        }

        if (prev_sum <= curr_sum) {
            break;
        }

        c = 0;
        while (c < cols) {
            int tmp = matrix[pos][c];
            matrix[pos][c] = matrix[pos - 1][c];
            matrix[pos - 1][c] = tmp;
            c++;
        }

        pos--;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insert_last_row_by_row_sum(int rows, int cols, int matrix[rows][cols])
{
    if (rows <= 1 || cols <= 0) {
        return;
    }

    int pos = rows - 1;
    while (pos > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vint64m2_t vprev_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m2_t vcurr_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t vprev =
                __riscv_vle32_v_i32m1((const int32_t *)&matrix[pos - 1][c], vl);
            vint32m1_t vcurr =
                __riscv_vle32_v_i32m1((const int32_t *)&matrix[pos][c], vl);

            vint64m2_t wprev = __riscv_vsext_vf2_i64m2(vprev, vl);
            vint64m2_t wcurr = __riscv_vsext_vf2_i64m2(vcurr, vl);

            vprev_acc = __riscv_vadd_vv_i64m2(vprev_acc, wprev, vl);
            vcurr_acc = __riscv_vadd_vv_i64m2(vcurr_acc, wcurr, vl);
            c += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vprev_red = __riscv_vredsum_vs_i64m2_i64m1(vprev_acc, vzero, vlmax);
        vint64m1_t vcurr_red = __riscv_vredsum_vs_i64m2_i64m1(vcurr_acc, vzero, vlmax);

        int64_t prev_sum64 = 0;
        int64_t curr_sum64 = 0;
        __riscv_vse64_v_i64m1(&prev_sum64, vprev_red, 1);
        __riscv_vse64_v_i64m1(&curr_sum64, vcurr_red, 1);

        long long prev_sum = (long long)prev_sum64;
        long long curr_sum = (long long)curr_sum64;

        if (prev_sum <= curr_sum) {
            break;
        }

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)&matrix[pos - 1][c], vl);
            vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)&matrix[pos][c], vl);

            __riscv_vse32_v_i32m1((int32_t *)&matrix[pos][c], vprev, vl);
            __riscv_vse32_v_i32m1((int32_t *)&matrix[pos - 1][c], vcurr, vl);
            c += (int)vl;
        }

        pos--;
    }
}

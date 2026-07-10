/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1474
 * Dataset record id: teacher::codenet_3515fe0c55d15801_variant_b::grounded_direct_v1
 * sample_id: codenet_3515fe0c55d15801_variant_b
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
int check_rotational_neighborhood_consistency(const int *matrix, int rows, int cols, int tolerance)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || tolerance < 0)
        return 0;

    int top = 0;
    int bottom = rows - 1;

    while (top <= bottom) {
        int c = 0;
        while (c < cols) {
            int mc = cols - 1 - c;

            long long sum_a = matrix[top * cols + c];
            long long sum_b = matrix[bottom * cols + mc];

            if (top > 0)
                sum_a += matrix[(top - 1) * cols + c];
            if (top + 1 < rows)
                sum_a += matrix[(top + 1) * cols + c];
            if (c > 0)
                sum_a += matrix[top * cols + (c - 1)];
            if (c + 1 < cols)
                sum_a += matrix[top * cols + (c + 1)];

            if (bottom > 0)
                sum_b += matrix[(bottom - 1) * cols + mc];
            if (bottom + 1 < rows)
                sum_b += matrix[(bottom + 1) * cols + mc];
            if (mc > 0)
                sum_b += matrix[bottom * cols + (mc - 1)];
            if (mc + 1 < cols)
                sum_b += matrix[bottom * cols + (mc + 1)];

            long long diff = sum_a - sum_b;
            if (diff < 0)
                diff = -diff;
            if (diff > tolerance)
                return 0;

            c++;
        }

        top++;
        bottom--;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_rotational_neighborhood_consistency(const int *matrix, int rows, int cols, int tolerance)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || tolerance < 0)
        return 0;

    const int32_t *mat = (const int32_t *)matrix;

    int top = 0;
    int bottom = rows - 1;

    while (top <= bottom) {
        const int32_t *top_row = mat + top * cols;
        const int32_t *bot_row = mat + bottom * cols;

        const int32_t *top_up = (top > 0) ? (mat + (top - 1) * cols) : (const int32_t *)0;
        const int32_t *top_dn = (top + 1 < rows) ? (mat + (top + 1) * cols) : (const int32_t *)0;

        const int32_t *bot_up = (bottom > 0) ? (mat + (bottom - 1) * cols) : (const int32_t *)0;
        const int32_t *bot_dn = (bottom + 1 < rows) ? (mat + (bottom + 1) * cols) : (const int32_t *)0;

        if (cols < 3) {
            for (int c = 0; c < cols; c++) {
                int mc = cols - 1 - c;

                long long sum_a = (long long)top_row[c];
                long long sum_b = (long long)bot_row[mc];

                if (top_up)
                    sum_a += (long long)top_up[c];
                if (top_dn)
                    sum_a += (long long)top_dn[c];
                if (c > 0)
                    sum_a += (long long)top_row[c - 1];
                if (c + 1 < cols)
                    sum_a += (long long)top_row[c + 1];

                if (bot_up)
                    sum_b += (long long)bot_up[mc];
                if (bot_dn)
                    sum_b += (long long)bot_dn[mc];
                if (mc > 0)
                    sum_b += (long long)bot_row[mc - 1];
                if (mc + 1 < cols)
                    sum_b += (long long)bot_row[mc + 1];

                long long diff = sum_a - sum_b;
                if (diff < 0)
                    diff = -diff;
                if (diff > (long long)tolerance)
                    return 0;
            }
        } else {
            {
                int c = 0;
                int mc = cols - 1;

                long long sum_a = (long long)top_row[c];
                long long sum_b = (long long)bot_row[mc];

                if (top_up)
                    sum_a += (long long)top_up[c];
                if (top_dn)
                    sum_a += (long long)top_dn[c];
                if (c + 1 < cols)
                    sum_a += (long long)top_row[c + 1];

                if (bot_up)
                    sum_b += (long long)bot_up[mc];
                if (bot_dn)
                    sum_b += (long long)bot_dn[mc];
                if (mc > 0)
                    sum_b += (long long)bot_row[mc - 1];

                long long diff = sum_a - sum_b;
                if (diff < 0)
                    diff = -diff;
                if (diff > (long long)tolerance)
                    return 0;
            }

            {
                int c = cols - 1;
                int mc = 0;

                long long sum_a = (long long)top_row[c];
                long long sum_b = (long long)bot_row[mc];

                if (top_up)
                    sum_a += (long long)top_up[c];
                if (top_dn)
                    sum_a += (long long)top_dn[c];
                if (c > 0)
                    sum_a += (long long)top_row[c - 1];

                if (bot_up)
                    sum_b += (long long)bot_up[mc];
                if (bot_dn)
                    sum_b += (long long)bot_dn[mc];
                if (mc + 1 < cols)
                    sum_b += (long long)bot_row[mc + 1];

                long long diff = sum_a - sum_b;
                if (diff < 0)
                    diff = -diff;
                if (diff > (long long)tolerance)
                    return 0;
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c - 1));
                ptrdiff_t stride = -(ptrdiff_t)sizeof(int32_t);
                int mc0 = cols - 1 - c;

                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t a_c_v = __riscv_vle32_v_i32m1((const int32_t *)(top_row + c), vl);
                vint32m1_t a_l_v = __riscv_vle32_v_i32m1((const int32_t *)(top_row + (c - 1)), vl);
                vint32m1_t a_r_v = __riscv_vle32_v_i32m1((const int32_t *)(top_row + (c + 1)), vl);
                vint32m1_t a_u_v = top_up ? __riscv_vle32_v_i32m1((const int32_t *)(top_up + c), vl) : z;
                vint32m1_t a_d_v = top_dn ? __riscv_vle32_v_i32m1((const int32_t *)(top_dn + c), vl) : z;

                vint32m1_t b_c_v = __riscv_vlse32_v_i32m1((const int32_t *)(bot_row + mc0), stride, vl);
                vint32m1_t b_l_v = __riscv_vlse32_v_i32m1((const int32_t *)(bot_row + (mc0 - 1)), stride, vl);
                vint32m1_t b_r_v = __riscv_vlse32_v_i32m1((const int32_t *)(bot_row + (mc0 + 1)), stride, vl);
                vint32m1_t b_u_v = bot_up ? __riscv_vlse32_v_i32m1((const int32_t *)(bot_up + mc0), stride, vl) : z;
                vint32m1_t b_d_v = bot_dn ? __riscv_vlse32_v_i32m1((const int32_t *)(bot_dn + mc0), stride, vl) : z;

                vint64m2_t sum_a = __riscv_vwadd_vv_i64m2(a_c_v, a_u_v, vl);
                sum_a = __riscv_vwadd_wv_i64m2(sum_a, a_d_v, vl);
                sum_a = __riscv_vwadd_wv_i64m2(sum_a, a_l_v, vl);
                sum_a = __riscv_vwadd_wv_i64m2(sum_a, a_r_v, vl);

                vint64m2_t sum_b = __riscv_vwadd_vv_i64m2(b_c_v, b_u_v, vl);
                sum_b = __riscv_vwadd_wv_i64m2(sum_b, b_d_v, vl);
                sum_b = __riscv_vwadd_wv_i64m2(sum_b, b_l_v, vl);
                sum_b = __riscv_vwadd_wv_i64m2(sum_b, b_r_v, vl);

                vint64m2_t diff = __riscv_vsub_vv_i64m2(sum_a, sum_b, vl);
                vint64m2_t neg = __riscv_vneg_v_i64m2(diff, vl);
                vint64m2_t adiff = __riscv_vmax_vv_i64m2(diff, neg, vl);

                vbool32_t bad = __riscv_vmsgt_vx_i64m2_b32(adiff, (long long)tolerance, vl);
                if (__riscv_vfirst_m_b32(bad, vl) >= 0)
                    return 0;

                c += (int)vl;
            }
        }

        top++;
        bottom--;
    }

    return 1;
}

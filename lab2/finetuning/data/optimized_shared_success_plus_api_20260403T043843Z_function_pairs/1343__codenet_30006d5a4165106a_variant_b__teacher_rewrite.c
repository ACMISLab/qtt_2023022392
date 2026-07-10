/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1343
 * Dataset record id: teacher::codenet_30006d5a4165106a_variant_b::grounded_direct_v1
 * sample_id: codenet_30006d5a4165106a_variant_b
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
int count_matching_neighborhoods(const int *a, const int *b, int rows, int cols, int stride) {
    int matches = 0;
    if (a == 0 || b == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum_a = 0;
            int sum_b = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * stride + (c - 1);
                sum_a += a[base] + a[base + 1] + a[base + 2];
                sum_b += b[base] + b[base + 1] + b[base + 2];
            }

            if (sum_a == sum_b) {
                matches++;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_matching_neighborhoods(const int *a, const int *b, int rows, int cols, int stride)
{
    if (a == 0 || b == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    const int interior_cols = cols - 2;
    size_t vl = __riscv_vsetvl_e32m1((size_t)interior_cols);
    const int vec_n = (int)vl;
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    int matches_tail = 0;

    for (int r = 1; r < rows - 1; ++r) {
        const int row_m1 = (r - 1) * stride;
        const int row_0  = r * stride;
        const int row_p1 = (r + 1) * stride;

        const int32_t *a_m1 = (const int32_t *)a + row_m1;
        const int32_t *a_0  = (const int32_t *)a + row_0;
        const int32_t *a_p1 = (const int32_t *)a + row_p1;

        const int32_t *b_m1 = (const int32_t *)b + row_m1;
        const int32_t *b_0  = (const int32_t *)b + row_0;
        const int32_t *b_p1 = (const int32_t *)b + row_p1;

        int i = 0;
        for (; i + vec_n <= interior_cols; i += vec_n) {
            vint32m1_t a00 = __riscv_vle32_v_i32m1(a_m1 + i + 0, vl);
            vint32m1_t a01 = __riscv_vle32_v_i32m1(a_m1 + i + 1, vl);
            vint32m1_t a02 = __riscv_vle32_v_i32m1(a_m1 + i + 2, vl);
            vint32m1_t a10 = __riscv_vle32_v_i32m1(a_0 + i + 0, vl);
            vint32m1_t a11 = __riscv_vle32_v_i32m1(a_0 + i + 1, vl);
            vint32m1_t a12 = __riscv_vle32_v_i32m1(a_0 + i + 2, vl);
            vint32m1_t a20 = __riscv_vle32_v_i32m1(a_p1 + i + 0, vl);
            vint32m1_t a21 = __riscv_vle32_v_i32m1(a_p1 + i + 1, vl);
            vint32m1_t a22 = __riscv_vle32_v_i32m1(a_p1 + i + 2, vl);

            vint32m1_t b00 = __riscv_vle32_v_i32m1(b_m1 + i + 0, vl);
            vint32m1_t b01 = __riscv_vle32_v_i32m1(b_m1 + i + 1, vl);
            vint32m1_t b02 = __riscv_vle32_v_i32m1(b_m1 + i + 2, vl);
            vint32m1_t b10 = __riscv_vle32_v_i32m1(b_0 + i + 0, vl);
            vint32m1_t b11 = __riscv_vle32_v_i32m1(b_0 + i + 1, vl);
            vint32m1_t b12 = __riscv_vle32_v_i32m1(b_0 + i + 2, vl);
            vint32m1_t b20 = __riscv_vle32_v_i32m1(b_p1 + i + 0, vl);
            vint32m1_t b21 = __riscv_vle32_v_i32m1(b_p1 + i + 1, vl);
            vint32m1_t b22 = __riscv_vle32_v_i32m1(b_p1 + i + 2, vl);

            vint32m1_t sa0 = __riscv_vadd_vv_i32m1(a00, a01, vl);
            sa0 = __riscv_vadd_vv_i32m1(sa0, a02, vl);
            vint32m1_t sa1 = __riscv_vadd_vv_i32m1(a10, a11, vl);
            sa1 = __riscv_vadd_vv_i32m1(sa1, a12, vl);
            vint32m1_t sa2 = __riscv_vadd_vv_i32m1(a20, a21, vl);
            sa2 = __riscv_vadd_vv_i32m1(sa2, a22, vl);
            vint32m1_t sum_a = __riscv_vadd_vv_i32m1(sa0, sa1, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, sa2, vl);

            vint32m1_t sb0 = __riscv_vadd_vv_i32m1(b00, b01, vl);
            sb0 = __riscv_vadd_vv_i32m1(sb0, b02, vl);
            vint32m1_t sb1 = __riscv_vadd_vv_i32m1(b10, b11, vl);
            sb1 = __riscv_vadd_vv_i32m1(sb1, b12, vl);
            vint32m1_t sb2 = __riscv_vadd_vv_i32m1(b20, b21, vl);
            sb2 = __riscv_vadd_vv_i32m1(sb2, b22, vl);
            vint32m1_t sum_b = __riscv_vadd_vv_i32m1(sb0, sb1, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, sb2, vl);

            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(sum_a, sum_b, vl);
            vacc = __riscv_vadd_vx_i32m1_m(meq, vacc, 1, vl);
        }

        for (; i < interior_cols; ++i) {
            int sum_a = a_m1[i] + a_m1[i + 1] + a_m1[i + 2];
            sum_a += a_0[i] + a_0[i + 1] + a_0[i + 2];
            sum_a += a_p1[i] + a_p1[i + 1] + a_p1[i + 2];

            int sum_b = b_m1[i] + b_m1[i + 1] + b_m1[i + 2];
            sum_b += b_0[i] + b_0[i + 1] + b_0[i + 2];
            sum_b += b_p1[i] + b_p1[i + 1] + b_p1[i + 2];

            matches_tail += (sum_a == sum_b);
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t matches_vec32 = 0;
    __riscv_vse32_v_i32m1(&matches_vec32, vres, 1);

    return (int)matches_vec32 + matches_tail;
}

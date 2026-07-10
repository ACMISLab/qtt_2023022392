/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0552
 * Dataset record id: teacher::codenet_129f3dac3be1b0f3_variant_b::grounded_direct_v1
 * sample_id: codenet_129f3dac3be1b0f3_variant_b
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
int matrix_neighbor_digit_accum(const int *input, int rows, int cols, int *output) {
    if (!input || !output || rows <= 0 || cols <= 0) {
        return -1;
    }

    int total_digits = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                output[idx] = 0;
                c++;
                continue;
            }

            long long sum = 0;
            int dr = -1;
            while (dr <= 1) {
                int dc = -1;
                while (dc <= 1) {
                    int nidx = (r + dr) * cols + (c + dc);
                    sum += input[nidx];
                    dc++;
                }
                dr++;
            }

            long long x = sum;
            if (x < 0) {
                x = -x;
            }

            int digits = 0;
            do {
                digits++;
                x /= 10;
            } while (x != 0);

            output[idx] = digits;
            total_digits += digits;
            c++;
        }
        r++;
    }

    return total_digits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_digit_accum(const int *input, int rows, int cols, int *output)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return -1;
    }

    int total_digits = 0;
    for (int r = 0; r < rows; ++r) {
        int *out_row = output + (size_t)r * (size_t)cols;

        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(out_row + c, vzero, vl);
                c += (int)vl;
            }
            continue;
        }

        out_row[0] = 0;
        if (cols > 1) {
            out_row[cols - 1] = 0;
        }
        if (cols <= 2) {
            continue;
        }

        const int *row_top = input + (size_t)(r - 1) * (size_t)cols;
        const int *row_mid = input + (size_t)r * (size_t)cols;
        const int *row_bot = input + (size_t)(r + 1) * (size_t)cols;

        for (int c = 1, interior_end = cols - 1; c < interior_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vint32m1_t t0 = __riscv_vle32_v_i32m1(row_top + c - 1, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(row_top + c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(row_top + c + 1, vl);
            vint32m1_t m0 = __riscv_vle32_v_i32m1(row_mid + c - 1, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(row_mid + c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(row_mid + c + 1, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_bot + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_bot + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_bot + c + 1, vl);

            vint64m2_t vsum = __riscv_vwadd_vx_i64m2(t0, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(t1, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(t2, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(m0, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(m1, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(m2, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(b0, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(b1, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(b2, 0, vl), vl);

            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vsum, 0, vl);
            vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(vsum, __riscv_vneg_v_i64m2(vsum, vl), mneg, vl);

            vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vbool32_t m;
            vint32m1_t vinc;
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 10LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 100LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 1000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 10000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 100000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 1000000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 10000000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 100000000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 1000000000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);
            m = __riscv_vmsge_vx_i64m2_b32(vabs, 10000000000LL, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vl);

            __riscv_vse32_v_i32m1(out_row + c, vdigits, vl);

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vdigits, vzero, vl);
            total_digits += __riscv_vmv_x_s_i32m1_i32(vred);

            c += (int)vl;
        }
    }

    return total_digits;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3067
 * Dataset record id: teacher::codenet_72699e9f2ae044a8_variant_b::grounded_direct_v1
 * sample_id: codenet_72699e9f2ae044a8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void neighborhood_sieve_filter(const float *input, float *output, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    unsigned char mask[rows][cols];
    int total = rows * cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = 1u;
        }
    }

    mask[0][0] = 0u;
    if (total > 1) {
        mask[1 / cols][1 % cols] = 0u;
    }

    for (int base = 2; base <= total / base; ++base) {
        if (mask[base / cols][base % cols]) {
            for (int multiple = base * 2; multiple < total; multiple += base) {
                mask[multiple / cols][multiple % cols] = 0u;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            float sum = 0.0f;
            int count = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const float *row_ptr = input + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            if (mask[r][c]) {
                output[r * cols + c] = sum / (float)count;
            } else {
                output[r * cols + c] = input[r * cols + c];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_sieve_filter(const float *input, float *output, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    unsigned char mask[rows][cols];
    int total = rows * cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = 1u;
        }
    }

    mask[0][0] = 0u;
    if (total > 1) {
        mask[1 / cols][1 % cols] = 0u;
    }

    for (int base = 2; base <= total / base; ++base) {
        if (mask[base / cols][base % cols]) {
            for (int multiple = base * 2; multiple < total; multiple += base) {
                mask[multiple / cols][multiple % cols] = 0u;
            }
        }
    }

    {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t vin = __riscv_vle32_v_f32m1(input + i, vl);
            __riscv_vse32_v_f32m1(output + i, vin, vl);
            i += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                continue;
            }
            if (!mask[r][c]) {
                continue;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            float sum = 0.0f;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const float *row_ptr = input + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += row_ptr[cc];
                    ++count;
                }
            }
            output[r * cols + c] = sum / (float)count;
        }
    }

    if (rows >= 3 && cols >= 3) {
        for (int r = 1; r < rows - 1; ++r) {
            const float *row_prev = input + (r - 1) * cols;
            const float *row_cur = input + r * cols;
            const float *row_next = input + (r + 1) * cols;
            float *out_row = output + r * cols;
            const unsigned char *mask_row = mask[r];

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));

                vfloat32m4_t s0 = __riscv_vle32_v_f32m4(row_prev + c - 1, vl);
                vfloat32m4_t s1 = __riscv_vle32_v_f32m4(row_prev + c, vl);
                vfloat32m4_t s2 = __riscv_vle32_v_f32m4(row_prev + c + 1, vl);
                vfloat32m4_t s3 = __riscv_vle32_v_f32m4(row_cur + c - 1, vl);
                vfloat32m4_t s4 = __riscv_vle32_v_f32m4(row_cur + c, vl);
                vfloat32m4_t s5 = __riscv_vle32_v_f32m4(row_cur + c + 1, vl);
                vfloat32m4_t s6 = __riscv_vle32_v_f32m4(row_next + c - 1, vl);
                vfloat32m4_t s7 = __riscv_vle32_v_f32m4(row_next + c, vl);
                vfloat32m4_t s8 = __riscv_vle32_v_f32m4(row_next + c + 1, vl);

                vfloat32m4_t sum = __riscv_vfadd_vv_f32m4(s0, s1, vl);
                sum = __riscv_vfadd_vv_f32m4(sum, s2, vl);
                sum = __riscv_vfadd_vv_f32m4(sum, s3, vl);
                sum = __riscv_vfadd_vv_f32m4(sum, s4, vl);
                sum = __riscv_vfadd_vv_f32m4(sum, s5, vl);
                sum = __riscv_vfadd_vv_f32m4(sum, s6, vl);
                sum = __riscv_vfadd_vv_f32m4(sum, s7, vl);
                sum = __riscv_vfadd_vv_f32m4(sum, s8, vl);

                vfloat32m4_t avg = __riscv_vfmul_vf_f32m4(sum, 0.1111111111111111f, vl);
                vfloat32m4_t vcur = __riscv_vle32_v_f32m4(row_cur + c, vl);
                vuint8m1_t vm = __riscv_vle8_v_u8m1(mask_row + c, vl);
                vbool8_t use_avg = __riscv_vmsne_vx_u8m1_b8(vm, 0, vl);
                vfloat32m4_t vout = __riscv_vmerge_vvm_f32m4(vcur, avg, use_avg, vl);
                __riscv_vse32_v_f32m4(out_row + c, vout, vl);

                c += (int)vl;
            }
        }
    }
}

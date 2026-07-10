/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4414
 * Dataset record id: teacher::codenet_aaed5af32f14e447_variant_b::grounded_direct_v1
 * sample_id: codenet_aaed5af32f14e447_variant_b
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
int diagonal_stride_neighborhood_accumulate(int rows, int cols,
                                           const float input[rows][cols],
                                           float output[rows][cols],
                                           unsigned char active[rows][cols]) {
    int chosen = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = 0.0f;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 2; i < limit; ++i) {
        if (active[i][i]) {
            float local_sum = 0.0f;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = i + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = i + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += input[rr][cc];
                }
            }
            output[i][i] = local_sum;
            ++chosen;

            for (int r = i * 2; r < rows; r += i) {
                for (int c = i * 2; c < cols; c += i) {
                    active[r][c] = 0;
                    output[r][c] += input[i][i] * 0.25f;
                }
            }
        }
    }

    return chosen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int diagonal_stride_neighborhood_accumulate(int rows, int cols, const float input[rows][cols],
                                           float output[rows][cols], unsigned char active[rows][cols])
{
    int chosen = 0;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(output[r] + c, vzero, vl);
            c += (int)vl;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 2; i < limit; ++i) {
        if (!active[i][i]) {
            continue;
        }

        float local_sum = 0.0f;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = i + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = i + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                local_sum += input[rr][cc];
            }
        }

        output[i][i] = local_sum;
        ++chosen;

        const float addv = input[i][i] * 0.25f;
        const int start = i * 2;
        const ptrdiff_t out_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(float);
        const ptrdiff_t act_stride = (ptrdiff_t)i;

        for (int r = start; r < rows; r += i) {
            int c = start;
            while (c < cols) {
                int remaining = cols - c;
                int count = (remaining + i - 1) / i;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                float *outp = output[r] + c;
                vfloat32m1_t vout = __riscv_vlse32_v_f32m1(outp, out_stride, vl);
                vout = __riscv_vfadd_vf_f32m1(vout, addv, vl);
                __riscv_vsse32_v_f32m1(outp, out_stride, vout, vl);

                unsigned char *actp = active[r] + c;
                vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(actp, act_stride, vzero8, vl);

                c += (int)vl * i;
            }
        }
    }

    return chosen;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1441
 * Dataset record id: teacher::codenet_341ce946192a6b5f_variant_b::grounded_direct_v1
 * sample_id: codenet_341ce946192a6b5f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int build_triangular_stencil(const int *input, int rows, int in_stride,
                             int *output, int out_stride, int *row_totals) {
    if (!input || !output || !row_totals || rows <= 0 || in_stride <= 0 || out_stride <= 0) {
        return -1;
    }
    if (in_stride < rows || out_stride < rows) {
        return -2;
    }

    for (int r = 0; r < rows; ++r) {
        int width = r + 1;
        int total = 0;

        for (int c = 0; c < width; ++c) {
            int value = input[r * in_stride + c];

            if (r == 0 || c == 0 || c == r) {
                value += 1;
            } else {
                int up_left = output[(r - 1) * out_stride + (c - 1)];
                int up = output[(r - 1) * out_stride + c];
                int left = output[r * out_stride + (c - 1)];
                value += (up_left + up + left) / 3;
            }

            output[r * out_stride + c] = value;
            total += value;
        }

        for (int c = width; c < out_stride; ++c) {
            output[r * out_stride + c] = 0;
        }

        row_totals[r] = total;
    }

    return rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_triangular_stencil(const int *input, int rows, int in_stride, int *output, int out_stride, int *row_totals)
{
    if (!input || !output || !row_totals || rows <= 0 || in_stride <= 0 || out_stride <= 0) {
        return -1;
    }
    if (in_stride < rows || out_stride < rows) {
        return -2;
    }

    for (int r = 0; r < rows; ++r) {
        const int *in_row = input + r * in_stride;
        int *out_row = output + r * out_stride;

        const int width = r + 1;

        out_row[0] = in_row[0] + 1;
        if (r == 0) {
        } else if (r == 1) {
            out_row[1] = in_row[1] + 1;
        } else {
            const int *prev_row = output + (r - 1) * out_stride;
            for (int c = 1; c < r; ++c) {
                int value = in_row[c];
                int sum = prev_row[c - 1] + prev_row[c] + out_row[c - 1];
                value += sum / 3;
                out_row[c] = value;
            }
            out_row[r] = in_row[r] + 1;
        }

        int c = width;
        while (c < out_stride) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(out_stride - c));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(out_row + c), vz, vl);
            c += (int)vl;
        }

        {
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            int idx = 0;
            while (idx < width) {
                const int rem = width - idx;
                const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                const int32_t *base = (const int32_t *)(out_row + idx);
                const vint32m1_t v = __riscv_vle32_v_i32m1_m(m, base, vlmax);
                vacc = __riscv_vadd_vv_i32m1_m(m, vacc, v, vlmax);
                idx += (int)vlmax;
            }

            const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
            const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
            row_totals[r] = __riscv_vmv_x_s_i32m1_i32(vsum);
        }
    }

    return rows;
}

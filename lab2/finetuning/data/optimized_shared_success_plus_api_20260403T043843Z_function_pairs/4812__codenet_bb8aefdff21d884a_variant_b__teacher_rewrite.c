/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4812
 * Dataset record id: teacher::codenet_bb8aefdff21d884a_variant_b::grounded_direct_v1
 * sample_id: codenet_bb8aefdff21d884a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int matrix_block_center(const int *input, int *output, int rows, int cols)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int limit = rows < cols ? rows : cols;
    int block = 1;
    for (int d = limit; d > 0; --d) {
        if ((rows % d == 0) && (cols % d == 0)) {
            block = d;
            break;
        }
    }

    if (block > 8) {
        block = 8;
    }

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            long sum = 0;
            int count = 0;
            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    sum += input[row_offset + c];
                    ++count;
                }
            }

            int mean = count > 0 ? (int)(sum / count) : 0;
            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    output[row_offset + c] = input[row_offset + c] - mean;
                }
            }
        }
    }

    return block;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_center(const int *input, int *output, int rows, int cols)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int limit = rows < cols ? rows : cols;
    int block = 1;
    for (int d = limit; d > 0; --d) {
        if ((rows % d == 0) && (cols % d == 0)) {
            block = d;
            break;
        }
    }

    if (block > 8) {
        block = 8;
    }

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            long tail_sum = 0;
            int count = (r_end - br) * (c_end - bc);
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - bc));
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                int c = bc;
                while (c + (int)vl <= c_end) {
                    vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(input + row_offset + c), vl);
                    vint64m2_t vwin = __riscv_vwadd_vx_i64m2(vin, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vwin, vl);
                    c += (int)vl;
                }
                for (; c < c_end; ++c) {
                    tail_sum += input[row_offset + c];
                }
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl);
            long vec_sum = 0;
            size_t vl1_64 = __riscv_vsetvl_e64m1(1);
            __riscv_vse64_v_i64m1(&vec_sum, vred, vl1_64);
            long sum = vec_sum + tail_sum;

            int mean = count > 0 ? (int)(sum / count) : 0;
            int neg_mean = (int)(0u - (unsigned int)mean);
            vl = __riscv_vsetvl_e32m1((size_t)(c_end - bc));
            vint32m1_t vneg = __riscv_vmv_v_x_i32m1(neg_mean, vl);

            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                int c = bc;
                while (c + (int)vl <= c_end) {
                    vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(input + row_offset + c), vl);
                    vint32m1_t vout = __riscv_vadd_vv_i32m1(vin, vneg, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(output + row_offset + c), vout, vl);
                    c += (int)vl;
                }
                for (; c < c_end; ++c) {
                    output[row_offset + c] = (int)((unsigned int)input[row_offset + c] + (unsigned int)neg_mean);
                }
            }
        }
    }

    return block;
}

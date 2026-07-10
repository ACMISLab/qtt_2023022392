/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2335
 * Dataset record id: teacher::codenet_54c6486cef0fbeb7_variant_b::grounded_direct_v1
 * sample_id: codenet_54c6486cef0fbeb7_variant_b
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
int adaptive_block_average_until_variation(
    const int *input,
    int *output,
    int rows,
    int cols,
    int stride,
    int max_block,
    long long target_variation)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int block = max_block;
    if (block < 1) {
        block = 1;
    }
    if (block > rows) {
        block = rows;
    }
    if (block > cols) {
        block = cols;
    }

    int finished = 0;

    while (block > 1 && finished == 0) {
        long long variation = 0;
        int br = 0;

        while (br < rows) {
            int bc = 0;
            while (bc < cols) {
                int r_end = br + block;
                int c_end = bc + block;
                if (r_end > rows) {
                    r_end = rows;
                }
                if (c_end > cols) {
                    c_end = cols;
                }

                long long sum = 0;
                int count = 0;
                int r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        sum += input[r * stride + c];
                        count++;
                        c++;
                    }
                    r++;
                }

                int avg = (count > 0) ? (int)(sum / count) : 0;

                r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        int idx = r * stride + c;
                        int v = input[idx];
                        output[idx] = avg;

                        long long d = (long long)v - (long long)avg;
                        if (d < 0) {
                            d = -d;
                        }
                        variation += d;
                        c++;
                    }
                    r++;
                }

                bc += block;
            }
            br += block;
        }

        if (variation >= target_variation) {
            finished = 1;
        } else {
            block--;
            target_variation -= target_variation / 5;
            if (target_variation < 0) {
                target_variation = 0;
            }
        }
    }

    if (finished == 0 && block == 1) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int idx = r * stride + c;
                output[idx] = input[idx];
                c++;
            }
            r++;
        }
    }

    return block;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adaptive_block_average_until_variation(const int *input, int *output, int rows, int cols, int stride, int max_block, long long target_variation)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int block = max_block;
    if (block < 1) {
        block = 1;
    }
    if (block > rows) {
        block = rows;
    }
    if (block > cols) {
        block = cols;
    }

    int finished = 0;

    while (block > 1 && finished == 0) {
        const size_t vlmax_var = __riscv_vsetvl_e32m1((size_t)cols);
        vint64m2_t vvar_acc = __riscv_vmv_v_x_i64m2(0, vlmax_var);
        int br = 0;

        while (br < rows) {
            int bc = 0;
            while (bc < cols) {
                int r_end = br + block;
                int c_end = bc + block;
                if (r_end > rows) {
                    r_end = rows;
                }
                if (c_end > cols) {
                    c_end = cols;
                }

                const int len = c_end - bc;
                const int height = r_end - br;
                const int count = len * height;

                const size_t vlmax_blk = __riscv_vsetvl_e32m1((size_t)len);
                vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax_blk);

                for (int r = br; r < r_end; ++r) {
                    const int *row_ptr = input + r * stride + bc;
                    int off = 0;
                    while (off < len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                        vint32m1_t vv32 = __riscv_vle32_v_i32m1(row_ptr + off, vl);
                        vint64m2_t vv64 = __riscv_vsext_vf2_i64m2(vv32, vl);
                        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vv64, vl);
                        off += (int)vl;
                    }
                }

                vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t red_sum = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, z64, vlmax_blk);
                long sum64 = 0;
                __riscv_vse64_v_i64m1(&sum64, red_sum, __riscv_vsetvl_e64m1(1));
                const long long sum = (long long)sum64;

                int avg = (count > 0) ? (int)(sum / count) : 0;

                for (int r = br; r < r_end; ++r) {
                    int *out_row = output + r * stride + bc;
                    const int *in_row = input + r * stride + bc;
                    int off = 0;
                    while (off < len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                        vint32m1_t vavg = __riscv_vmv_v_x_i32m1(avg, vl);
                        vint32m1_t vin = __riscv_vle32_v_i32m1(in_row + off, vl);
                        __riscv_vse32_v_i32m1(out_row + off, vavg, vl);

                        vint64m2_t vin64 = __riscv_vsext_vf2_i64m2(vin, vl);
                        vint64m2_t vdiff = __riscv_vsub_vx_i64m2(vin64, (int64_t)avg, vl);
                        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vdiff, 0, vl);
                        vint64m2_t vdiff_neg = __riscv_vneg_v_i64m2(vdiff, vl);
                        vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(vdiff, vdiff_neg, mneg, vl);
                        vvar_acc = __riscv_vadd_vv_i64m2(vvar_acc, vabs, vl);

                        off += (int)vl;
                    }
                }

                bc += block;
            }
            br += block;
        }

        vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red_var = __riscv_vredsum_vs_i64m2_i64m1(vvar_acc, z64, vlmax_var);
        long variation64 = 0;
        __riscv_vse64_v_i64m1(&variation64, red_var, __riscv_vsetvl_e64m1(1));
        long long variation = (long long)variation64;

        if (variation >= target_variation) {
            finished = 1;
        } else {
            block--;
            target_variation -= target_variation / 5;
            if (target_variation < 0) {
                target_variation = 0;
            }
        }
    }

    if (finished == 0 && block == 1) {
        for (int r = 0; r < rows; ++r) {
            const int *in_row = input + r * stride;
            int *out_row = output + r * stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(in_row + c, vl);
                __riscv_vse32_v_i32m1(out_row + c, v, vl);
                c += (int)vl;
            }
        }
    }

    return block;
}

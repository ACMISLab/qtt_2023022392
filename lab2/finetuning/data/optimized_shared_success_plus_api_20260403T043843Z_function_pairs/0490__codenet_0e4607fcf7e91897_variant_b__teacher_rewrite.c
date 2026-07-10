/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0490
 * Dataset record id: teacher::codenet_0e4607fcf7e91897_variant_b::grounded_direct_v1
 * sample_id: codenet_0e4607fcf7e91897_variant_b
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
int local_block_reorder(int *matrix, int rows, int cols, int stride, int rounds)
{
    int round, br, bc, i, j;
    int total_swaps = 0;

    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols || rounds <= 0) {
        return 0;
    }

    for (round = 0; round < rounds; ++round) {
        int swaps_this_round = 0;
        int phase_r = round & 1;
        int phase_c = (round >> 1) & 1;

        for (br = phase_r; br + 1 < rows; br += 2) {
            for (bc = phase_c; bc + 1 < cols; bc += 2) {
                int idx[4];
                idx[0] = br * stride + bc;
                idx[1] = idx[0] + 1;
                idx[2] = idx[0] + stride;
                idx[3] = idx[2] + 1;

                for (i = 0; i < 3; ++i) {
                    for (j = 0; j < 3 - i; ++j) {
                        if (matrix[idx[j]] > matrix[idx[j + 1]]) {
                            int t = matrix[idx[j]];
                            matrix[idx[j]] = matrix[idx[j + 1]];
                            matrix[idx[j + 1]] = t;
                            ++swaps_this_round;
                        }
                    }
                }
            }
        }

        total_swaps += swaps_this_round;
        if (swaps_this_round == 0) {
            break;
        }
    }

    return total_swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int local_block_reorder(int *matrix, int rows, int cols, int stride, int rounds)
{
    int total_swaps = 0;

    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols || rounds <= 0) {
        return 0;
    }

    for (int round = 0; round < rounds; ++round) {
        int swaps_this_round = 0;
        int phase_r = round & 1;
        int phase_c = (round >> 1) & 1;
        int block_count = (cols - phase_c) / 2;

        ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

        for (int br = phase_r; br + 1 < rows; br += 2) {
            int *row0 = matrix + br * stride + phase_c;
            int *row1 = row0 + stride;
            int blk = 0;

            while (blk < block_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(block_count - blk));

                vint32m1_t a = __riscv_vlse32_v_i32m1(row0 + 2 * blk, byte_stride, vl);
                vint32m1_t b = __riscv_vlse32_v_i32m1(row0 + 2 * blk + 1, byte_stride, vl);
                vint32m1_t c = __riscv_vlse32_v_i32m1(row1 + 2 * blk, byte_stride, vl);
                vint32m1_t d = __riscv_vlse32_v_i32m1(row1 + 2 * blk + 1, byte_stride, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                int32_t part;

                vbool32_t m;
                vint32m1_t vcnt;
                vint32m1_t vsum;

                m = __riscv_vmslt_vv_i32m1_b32(b, a, vl);
                vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
                vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vacc, vl);
                __riscv_vse32_v_i32m1(&part, vsum, 1);
                swaps_this_round += (int)part;
                {
                    vint32m1_t lo = __riscv_vmin_vv_i32m1(a, b, vl);
                    vint32m1_t hi = __riscv_vmax_vv_i32m1(a, b, vl);
                    a = lo;
                    b = hi;
                }

                m = __riscv_vmslt_vv_i32m1_b32(c, b, vl);
                vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
                vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vacc, vl);
                __riscv_vse32_v_i32m1(&part, vsum, 1);
                swaps_this_round += (int)part;
                {
                    vint32m1_t lo = __riscv_vmin_vv_i32m1(b, c, vl);
                    vint32m1_t hi = __riscv_vmax_vv_i32m1(b, c, vl);
                    b = lo;
                    c = hi;
                }

                m = __riscv_vmslt_vv_i32m1_b32(d, c, vl);
                vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
                vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vacc, vl);
                __riscv_vse32_v_i32m1(&part, vsum, 1);
                swaps_this_round += (int)part;
                {
                    vint32m1_t lo = __riscv_vmin_vv_i32m1(c, d, vl);
                    vint32m1_t hi = __riscv_vmax_vv_i32m1(c, d, vl);
                    c = lo;
                    d = hi;
                }

                m = __riscv_vmslt_vv_i32m1_b32(b, a, vl);
                vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
                vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vacc, vl);
                __riscv_vse32_v_i32m1(&part, vsum, 1);
                swaps_this_round += (int)part;
                {
                    vint32m1_t lo = __riscv_vmin_vv_i32m1(a, b, vl);
                    vint32m1_t hi = __riscv_vmax_vv_i32m1(a, b, vl);
                    a = lo;
                    b = hi;
                }

                m = __riscv_vmslt_vv_i32m1_b32(c, b, vl);
                vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
                vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vacc, vl);
                __riscv_vse32_v_i32m1(&part, vsum, 1);
                swaps_this_round += (int)part;
                {
                    vint32m1_t lo = __riscv_vmin_vv_i32m1(b, c, vl);
                    vint32m1_t hi = __riscv_vmax_vv_i32m1(b, c, vl);
                    b = lo;
                    c = hi;
                }

                m = __riscv_vmslt_vv_i32m1_b32(b, a, vl);
                vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
                vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vacc, vl);
                __riscv_vse32_v_i32m1(&part, vsum, 1);
                swaps_this_round += (int)part;
                {
                    vint32m1_t lo = __riscv_vmin_vv_i32m1(a, b, vl);
                    vint32m1_t hi = __riscv_vmax_vv_i32m1(a, b, vl);
                    a = lo;
                    b = hi;
                }

                __riscv_vsse32_v_i32m1(row0 + 2 * blk, byte_stride, a, vl);
                __riscv_vsse32_v_i32m1(row0 + 2 * blk + 1, byte_stride, b, vl);
                __riscv_vsse32_v_i32m1(row1 + 2 * blk, byte_stride, c, vl);
                __riscv_vsse32_v_i32m1(row1 + 2 * blk + 1, byte_stride, d, vl);

                blk += (int)vl;
            }
        }

        total_swaps += swaps_this_round;
        if (swaps_this_round == 0) {
            break;
        }
    }

    return total_swaps;
}

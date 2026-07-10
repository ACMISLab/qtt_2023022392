/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6988
 * Dataset record id: teacher::codenet_9e44320d66ff3cac_variant_b::grounded_direct_v1
 * sample_id: codenet_9e44320d66ff3cac_variant_b
 * split: val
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
void accumulate_block_square_neighborhood(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0)
        return;

    const int block_h = 4;
    const int block_w = 4;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows)
            r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols)
                c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        int row_base = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            int value = src[row_base + cc];
                            if (value >= 0) {
                                long long target = (long long)value;
                                for (long long k = 0; k * k <= target; ++k) {
                                    if (k * k == target) {
                                        sum += value;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    dst[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_block_square_neighborhood(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0)
        return;

    const int block_h = 4;
    const int block_w = 4;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows)
            r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols)
                c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                while (c < c_end) {
                    if (c >= 1 && c < cols - 1) {
                        int avl = c_end - c;
                        int interior_limit = (cols - 1) - c;
                        if (avl > interior_limit)
                            avl = interior_limit;

                        if (avl > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
                            vint32m1_t sum_vec = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                            int r0 = (r > 0) ? (r - 1) : r;
                            int r1 = (r + 1 < rows) ? (r + 1) : r;

                            for (int rr = r0; rr <= r1; ++rr) {
                                int row_base = rr * cols;
                                const int32_t *row_ptr = (const int32_t *)(src + row_base + c - 1);

                                vint32m1_t v_left = __riscv_vle32_v_i32m1(row_ptr, vl);
                                vint32m1_t v_mid = __riscv_vle32_v_i32m1(row_ptr + 1, vl);
                                vint32m1_t v_right = __riscv_vle32_v_i32m1(row_ptr + 2, vl);

                                vbool32_t ml_ge0 = __riscv_vmsge_vx_i32m1_b32(v_left, 0, vl);
                                vbool32_t mm_ge0 = __riscv_vmsge_vx_i32m1_b32(v_mid, 0, vl);
                                vbool32_t mr_ge0 = __riscv_vmsge_vx_i32m1_b32(v_right, 0, vl);

                                vint32m1_t xl = __riscv_vmerge_vvm_i32m1(vzero, v_left, ml_ge0, vl);
                                vint32m1_t xm = __riscv_vmerge_vvm_i32m1(vzero, v_mid, mm_ge0, vl);
                                vint32m1_t xr = __riscv_vmerge_vvm_i32m1(vzero, v_right, mr_ge0, vl);

                                vfloat32m1_t fl = __riscv_vfcvt_f_x_v_f32m1(xl, vl);
                                vfloat32m1_t fm = __riscv_vfcvt_f_x_v_f32m1(xm, vl);
                                vfloat32m1_t fr = __riscv_vfcvt_f_x_v_f32m1(xr, vl);

                                vfloat32m1_t sl = __riscv_vfsqrt_v_f32m1(fl, vl);
                                vfloat32m1_t sm = __riscv_vfsqrt_v_f32m1(fm, vl);
                                vfloat32m1_t sr = __riscv_vfsqrt_v_f32m1(fr, vl);

                                vint32m1_t rl = __riscv_vfcvt_x_f_v_i32m1(sl, vl);
                                vint32m1_t rm = __riscv_vfcvt_x_f_v_i32m1(sm, vl);
                                vint32m1_t rr2 = __riscv_vfcvt_x_f_v_i32m1(sr, vl);

                                vint32m1_t rl2 = __riscv_vmul_vv_i32m1(rl, rl, vl);
                                vint32m1_t rm2 = __riscv_vmul_vv_i32m1(rm, rm, vl);
                                vint32m1_t rr2sq = __riscv_vmul_vv_i32m1(rr2, rr2, vl);

                                vint32m1_t rlp1 = __riscv_vadd_vx_i32m1(rl, 1, vl);
                                vint32m1_t rmp1 = __riscv_vadd_vx_i32m1(rm, 1, vl);
                                vint32m1_t rrp1 = __riscv_vadd_vx_i32m1(rr2, 1, vl);

                                vint32m1_t rlp1sq = __riscv_vmul_vv_i32m1(rlp1, rlp1, vl);
                                vint32m1_t rmp1sq = __riscv_vmul_vv_i32m1(rmp1, rmp1, vl);
                                vint32m1_t rrp1sq = __riscv_vmul_vv_i32m1(rrp1, rrp1, vl);

                                vbool32_t ml_sq = __riscv_vmor_mm_b32(__riscv_vmseq_vv_i32m1_b32(rl2, xl, vl),
                                                                     __riscv_vmseq_vv_i32m1_b32(rlp1sq, xl, vl), vl);
                                vbool32_t mm_sq = __riscv_vmor_mm_b32(__riscv_vmseq_vv_i32m1_b32(rm2, xm, vl),
                                                                     __riscv_vmseq_vv_i32m1_b32(rmp1sq, xm, vl), vl);
                                vbool32_t mr_sq = __riscv_vmor_mm_b32(__riscv_vmseq_vv_i32m1_b32(rr2sq, xr, vl),
                                                                     __riscv_vmseq_vv_i32m1_b32(rrp1sq, xr, vl), vl);

                                ml_sq = __riscv_vmand_mm_b32(ml_sq, ml_ge0, vl);
                                mm_sq = __riscv_vmand_mm_b32(mm_sq, mm_ge0, vl);
                                mr_sq = __riscv_vmand_mm_b32(mr_sq, mr_ge0, vl);

                                v_left = __riscv_vmerge_vvm_i32m1(vzero, v_left, ml_sq, vl);
                                v_mid = __riscv_vmerge_vvm_i32m1(vzero, v_mid, mm_sq, vl);
                                v_right = __riscv_vmerge_vvm_i32m1(vzero, v_right, mr_sq, vl);

                                sum_vec = __riscv_vadd_vv_i32m1(sum_vec, v_left, vl);
                                sum_vec = __riscv_vadd_vv_i32m1(sum_vec, v_mid, vl);
                                sum_vec = __riscv_vadd_vv_i32m1(sum_vec, v_right, vl);
                            }

                            __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), sum_vec, vl);
                            c += (int)vl;
                            continue;
                        }
                    }

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        int row_base = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            int value = src[row_base + cc];
                            if (value >= 0) {
                                long long target = (long long)value;
                                for (long long k = 0; k * k <= target; ++k) {
                                    if (k * k == target) {
                                        sum += value;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    dst[r * cols + c] = sum;
                    ++c;
                }
            }
        }
    }
}

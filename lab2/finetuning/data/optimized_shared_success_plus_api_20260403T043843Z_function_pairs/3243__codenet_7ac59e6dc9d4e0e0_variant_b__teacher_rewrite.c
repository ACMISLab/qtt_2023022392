/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3243
 * Dataset record id: teacher::codenet_7ac59e6dc9d4e0e0_variant_b::grounded_direct_v1
 * sample_id: codenet_7ac59e6dc9d4e0e0_variant_b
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
int block_cross_match_score(int rows, int cols, const int a[rows][cols], const int b[rows][cols]) {
    int score = 0;

    for (int bi = 0; bi < rows; bi += 2) {
        for (int bj = 0; bj < cols; bj += 2) {
            int block_h = (bi + 1 < rows) ? 2 : 1;
            int block_w = (bj + 1 < cols) ? 2 : 1;

            for (int oi = 0; oi < block_h; ++oi) {
                for (int oj = 0; oj < block_w; ++oj) {
                    int value = a[bi + oi][bj + oj];
                    int matched = 0;

                    for (int pi = 0; pi < block_h; ++pi) {
                        for (int pj = 0; pj < block_w; ++pj) {
                            if (oi == pi && oj == pj) {
                                continue;
                            }
                            if (value == b[bi + pi][bj + pj]) {
                                ++score;
                                matched = 1;
                                break;
                            }
                        }
                        if (matched) {
                            break;
                        }
                    }
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_cross_match_score(int rows, int cols, const int a[rows][cols], const int b[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    const ptrdiff_t pair_stride = (ptrdiff_t)(2 * sizeof(int32_t));
    const int col_pairs = cols >> 1;

    for (int bi = 0; bi + 1 < rows; bi += 2) {
        for (int blk = 0; blk < col_pairs; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(col_pairs - blk));
            int bj = blk << 1;

            const int32_t *a0_even = (const int32_t *)&a[bi][bj];
            const int32_t *a0_odd = a0_even + 1;
            const int32_t *a1_even = (const int32_t *)&a[bi + 1][bj];
            const int32_t *a1_odd = a1_even + 1;

            const int32_t *b0_even = (const int32_t *)&b[bi][bj];
            const int32_t *b0_odd = b0_even + 1;
            const int32_t *b1_even = (const int32_t *)&b[bi + 1][bj];
            const int32_t *b1_odd = b1_even + 1;

            const vint32m1_t va00 = __riscv_vlse32_v_i32m1(a0_even, pair_stride, vl);
            const vint32m1_t va01 = __riscv_vlse32_v_i32m1(a0_odd, pair_stride, vl);
            const vint32m1_t va10 = __riscv_vlse32_v_i32m1(a1_even, pair_stride, vl);
            const vint32m1_t va11 = __riscv_vlse32_v_i32m1(a1_odd, pair_stride, vl);

            const vint32m1_t vb00 = __riscv_vlse32_v_i32m1(b0_even, pair_stride, vl);
            const vint32m1_t vb01 = __riscv_vlse32_v_i32m1(b0_odd, pair_stride, vl);
            const vint32m1_t vb10 = __riscv_vlse32_v_i32m1(b1_even, pair_stride, vl);
            const vint32m1_t vb11 = __riscv_vlse32_v_i32m1(b1_odd, pair_stride, vl);

            vbool32_t m00 = __riscv_vmseq_vv_i32m1_b32(va00, vb01, vl);
            m00 = __riscv_vmor_mm_b32(m00, __riscv_vmseq_vv_i32m1_b32(va00, vb10, vl), vl);
            m00 = __riscv_vmor_mm_b32(m00, __riscv_vmseq_vv_i32m1_b32(va00, vb11, vl), vl);

            vbool32_t m01 = __riscv_vmseq_vv_i32m1_b32(va01, vb00, vl);
            m01 = __riscv_vmor_mm_b32(m01, __riscv_vmseq_vv_i32m1_b32(va01, vb10, vl), vl);
            m01 = __riscv_vmor_mm_b32(m01, __riscv_vmseq_vv_i32m1_b32(va01, vb11, vl), vl);

            vbool32_t m10 = __riscv_vmseq_vv_i32m1_b32(va10, vb00, vl);
            m10 = __riscv_vmor_mm_b32(m10, __riscv_vmseq_vv_i32m1_b32(va10, vb01, vl), vl);
            m10 = __riscv_vmor_mm_b32(m10, __riscv_vmseq_vv_i32m1_b32(va10, vb11, vl), vl);

            vbool32_t m11 = __riscv_vmseq_vv_i32m1_b32(va11, vb00, vl);
            m11 = __riscv_vmor_mm_b32(m11, __riscv_vmseq_vv_i32m1_b32(va11, vb01, vl), vl);
            m11 = __riscv_vmor_mm_b32(m11, __riscv_vmseq_vv_i32m1_b32(va11, vb10, vl), vl);

            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m00, vcnt, 1, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m01, vcnt, 1, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m10, vcnt, 1, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m11, vcnt, 1, vl);

            vint64m2_t vcnt64 = __riscv_vwadd_vx_i64m2(vcnt, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, vcnt64, vl);
            blk += (int)vl;
        }
    }

    long long tail = 0;

    if ((cols & 1) != 0) {
        int j = cols - 1;
        for (int bi = 0; bi + 1 < rows; bi += 2) {
            int a0 = a[bi][j];
            int a1 = a[bi + 1][j];
            int b0 = b[bi][j];
            int b1 = b[bi + 1][j];
            tail += (a0 == b1);
            tail += (a1 == b0);
        }
    }

    if ((rows & 1) != 0) {
        int r = rows - 1;
        for (int bj = 0; bj + 1 < cols; bj += 2) {
            int a0 = a[r][bj];
            int a1 = a[r][bj + 1];
            int b0 = b[r][bj];
            int b1 = b[r][bj + 1];
            tail += (a0 == b1);
            tail += (a1 == b0);
        }
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vinit, vlmax);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, vred, 1);
    return (int)((long long)tmp[0] + tail);
}

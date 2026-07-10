/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7268
 * Dataset record id: teacher::codenet_524b6767e5b40283_variant_b::grounded_direct_v1
 * sample_id: codenet_524b6767e5b40283_variant_b
 * split: test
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
int count_nonuniform_2x2_blocks_tiled(const int *mat, int rows, int cols, int stride, int target_sum) {
    if (!mat || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    int count = 0;
    const int block_h = 8;
    const int block_w = 8;

    for (int bi = 0; bi < rows - 1; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows - 1) {
            i_end = rows - 1;
        }

        for (int bj = 0; bj < cols - 1; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols - 1) {
                j_end = cols - 1;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *r0 = mat + i * stride;
                const int *r1 = r0 + stride;

                for (int j = bj; j < j_end; ++j) {
                    int v00 = r0[j];
                    int v01 = r0[j + 1];
                    int v10 = r1[j];
                    int v11 = r1[j + 1];
                    int sum = v00 + v01 + v10 + v11;

                    if (sum == target_sum && ((v00 ^ v01) | (v00 ^ v10) | (v00 ^ v11))) {
                        count++;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_nonuniform_2x2_blocks_tiled(const int *mat, int rows, int cols, int stride, int target_sum)
{
    if (!mat || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    int count = 0;
    const int block_h = 8;
    const int block_w = 8;

    for (int bi = 0; bi < rows - 1; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows - 1) {
            i_end = rows - 1;
        }

        for (int bj = 0; bj < cols - 1; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols - 1) {
                j_end = cols - 1;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *r0 = mat + i * stride;
                const int *r1 = r0 + stride;
                const int len = j_end - bj;
                size_t vl = __riscv_vsetvl_e32m1((size_t)len);
                const int vec_end = j_end - (len % (int)vl);

                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                for (int j = bj; j < vec_end; j += (int)vl) {
                    const vint32m1_t vv00 = __riscv_vle32_v_i32m1(r0 + j, vl);
                    const vint32m1_t vv01 = __riscv_vle32_v_i32m1(r0 + j + 1, vl);
                    const vint32m1_t vv10 = __riscv_vle32_v_i32m1(r1 + j, vl);
                    const vint32m1_t vv11 = __riscv_vle32_v_i32m1(r1 + j + 1, vl);

                    const vint32m1_t s0 = __riscv_vadd_vv_i32m1(vv00, vv01, vl);
                    const vint32m1_t s1 = __riscv_vadd_vv_i32m1(vv10, vv11, vl);
                    const vint32m1_t vsum = __riscv_vadd_vv_i32m1(s0, s1, vl);

                    const vbool32_t msum = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vl);

                    const vint32m1_t vx01 = __riscv_vxor_vv_i32m1(vv00, vv01, vl);
                    const vint32m1_t vx10 = __riscv_vxor_vv_i32m1(vv00, vv10, vl);
                    const vint32m1_t vx11 = __riscv_vxor_vv_i32m1(vv00, vv11, vl);
                    vint32m1_t vdiff = __riscv_vor_vv_i32m1(vx01, vx10, vl);
                    vdiff = __riscv_vor_vv_i32m1(vdiff, vx11, vl);
                    const vbool32_t mnu = __riscv_vmsne_vx_i32m1_b32(vdiff, 0, vl);

                    const vbool32_t mhit = __riscv_vmand_mm_b32(msum, mnu, vl);
                    const vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, mhit, vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);
                }

                const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
                count += __riscv_vmv_x_s_i32m1_i32(vred);

                for (int j = vec_end; j < j_end; ++j) {
                    const int v00 = r0[j];
                    const int v01 = r0[j + 1];
                    const int v10 = r1[j];
                    const int v11 = r1[j + 1];
                    const int sum = v00 + v01 + v10 + v11;
                    if (sum == target_sum && ((v00 ^ v01) | (v00 ^ v10) | (v00 ^ v11))) {
                        count++;
                    }
                }
            }
        }
    }

    return count;
}

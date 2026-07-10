/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3632
 * Dataset record id: teacher::codenet_8b6c69148144a94f_variant_b::grounded_direct_v1
 * sample_id: codenet_8b6c69148144a94f_variant_b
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
int count_block_sums_equal(const int *matrix, int rows, int cols, int block_h, int block_w, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int hits = 0;
    for (int bi = 0; bi <= rows - block_h; ++bi) {
        for (int bj = 0; bj <= cols - block_w; ++bj) {
            int sum = 0;
            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (bi + i) * cols + bj;
                for (int j = 0; j < block_w; ++j) {
                    sum += row_ptr[j];
                }
            }
            if (sum == target) {
                ++hits;
            }
        }
    }
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_sums_equal(const int *matrix, int rows, int cols, int block_h, int block_w, int target)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int hits = 0;
    size_t vl = __riscv_vsetvl_e32m1((size_t)block_w);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    size_t vl1 = __riscv_vsetvl_e32m1(1);

    for (int bi = 0; bi <= rows - block_h; ++bi) {
        for (int bj = 0; bj <= cols - block_w; ++bj) {
            int sum = 0;
            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (bi + i) * cols + bj;
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                int j = 0;
                for (; j + (int)vl <= block_w; j += (int)vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                int rem = block_w - j;
                if (rem) {
                    vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(row_ptr + j), vl);
                    v = __riscv_vmerge_vxm_i32m1(v, 0, mask, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t partial = 0;
                __riscv_vse32_v_i32m1(&partial, vred, vl1);
                sum += (int)partial;
            }
            if (sum == target) {
                ++hits;
            }
        }
    }

    return hits;
}

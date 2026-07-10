/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1923
 * Dataset record id: teacher::codenet_4504dc358482e16a_variant_b::grounded_direct_v1
 * sample_id: codenet_4504dc358482e16a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void build_row_merge_pyramid(int rows, int cols, const float src[rows][cols], float tree[2 * rows - 1][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int leaf_base = rows - 1;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            tree[leaf_base + r][c] = src[r][c];
        }
    }

    for (int index = leaf_base - 1; index >= 0; --index) {
        int l = 2 * index + 1;
        int rr = l + 1;
        for (int c = 0; c < cols; ++c) {
            float left = tree[l][c];
            float right = tree[rr][c];
            float diff = left - right;
            if (diff < 0.0f) {
                diff = -diff;
            }
            tree[index][c] = 0.5f * (left + right) + 0.1f * diff;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_row_merge_pyramid(int rows, int cols, const float src[rows][cols], float tree[2 * rows - 1][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int leaf_base = rows - 1;
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(&src[r][c], vl);
            __riscv_vse32_v_f32m1(&tree[leaf_base + r][c], vsrc, vl);
            c += (int)vl;
        }
    }

    for (int index = leaf_base - 1; index >= 0; --index) {
        int l = 2 * index + 1;
        int rr = l + 1;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&tree[l][c], vl);
            vfloat32m1_t vright = __riscv_vle32_v_f32m1(&tree[rr][c], vl);
            vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vleft, vright, vl);
            vfloat32m1_t vbase = __riscv_vfmul_vf_f32m1(vsum, 0.5f, vl);

            vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vleft, vright, vl);
            vbool32_t mneg = __riscv_vmflt_vf_f32m1_b32(vdiff, 0.0f, vl);
            vfloat32m1_t vneg = __riscv_vfneg_v_f32m1(vdiff, vl);
            vdiff = __riscv_vmerge_vvm_f32m1(vdiff, vneg, mneg, vl);

            vfloat32m1_t vres = __riscv_vfmacc_vf_f32m1(vbase, 0.1f, vdiff, vl);
            __riscv_vse32_v_f32m1(&tree[index][c], vres, vl);

            c += (int)vl;
        }
    }
}

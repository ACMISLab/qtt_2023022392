/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2702
 * Dataset record id: teacher::codenet_63c6b807073985da_variant_b::grounded_direct_v1
 * sample_id: codenet_63c6b807073985da_variant_b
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
int relax_upper_rows_from_lower(const float *src, float *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * cols + c] = src[r * cols + c];
        }
    }

    for (int r = rows / 2; r >= 1; --r) {
        int parent = r - 1;
        int child = r;

        for (int c = 0; c < cols; ++c) {
            float acc = dst[parent * cols + c];
            int cnt = 1;

            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc >= 0 && cc < cols) {
                    acc += dst[child * cols + cc];
                    cnt++;
                }
            }

            dst[parent * cols + c] = acc / (float)cnt;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_upper_rows_from_lower(const float *src, float *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    const float inv3 = 1.0f / 3.0f;

    for (int r = 0; r < rows; ++r) {
        const float *srow = src + r * cols;
        float *drow = dst + r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(srow + c, vl);
            __riscv_vse32_v_f32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    for (int r = rows / 2; r >= 1; --r) {
        float *parent_row = dst + (r - 1) * cols;
        float *child_row = dst + r * cols;

        if (cols == 1) {
            parent_row[0] = (parent_row[0] + child_row[0]) * 0.5f;
            continue;
        }

        parent_row[0] = (parent_row[0] + child_row[0] + child_row[1]) * inv3;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vfloat32m1_t vp = __riscv_vle32_v_f32m1(parent_row + c, vl);
            vfloat32m1_t vlft = __riscv_vle32_v_f32m1(child_row + c - 1, vl);
            vfloat32m1_t vmid = __riscv_vle32_v_f32m1(child_row + c, vl);
            vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(child_row + c + 1, vl);

            vfloat32m1_t acc = __riscv_vfadd_vv_f32m1(vp, vlft, vl);
            acc = __riscv_vfadd_vv_f32m1(acc, vmid, vl);
            acc = __riscv_vfadd_vv_f32m1(acc, vrgt, vl);
            acc = __riscv_vfmul_vf_f32m1(acc, 0.25f, vl);

            __riscv_vse32_v_f32m1(parent_row + c, acc, vl);
            c += (int)vl;
        }

        parent_row[cols - 1] =
            (parent_row[cols - 1] + child_row[cols - 2] + child_row[cols - 1]) * inv3;
    }

    return 0;
}

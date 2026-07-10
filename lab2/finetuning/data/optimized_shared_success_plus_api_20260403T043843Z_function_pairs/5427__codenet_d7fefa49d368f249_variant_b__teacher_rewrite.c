/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5427
 * Dataset record id: teacher::codenet_d7fefa49d368f249_variant_b::grounded_direct_v1
 * sample_id: codenet_d7fefa49d368f249_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int collect_dense_cells(const float *grid, int rows, int cols, int stride,
                        float threshold, int *indices, int max_indices) {
    int count = 0;
    if (!grid || !indices || rows < 3 || cols < 3 || stride < cols || max_indices <= 0) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const float *top = grid + (r - 1) * stride;
        const float *mid = grid + r * stride;
        const float *bot = grid + (r + 1) * stride;

        for (int c = 1; c < cols - 1; ++c) {
            float neighborhood_sum =
                top[c - 1] + top[c] + top[c + 1] +
                mid[c - 1] + mid[c] + mid[c + 1] +
                bot[c - 1] + bot[c] + bot[c + 1];

            if (neighborhood_sum >= threshold) {
                if (count < max_indices) {
                    indices[count] = r * cols + c;
                }
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_dense_cells(const float *grid, int rows, int cols, int stride,
                        float threshold, int *indices, int max_indices) {
    int count = 0;
    if (!grid || !indices || rows < 3 || cols < 3 || stride < cols || max_indices <= 0) {
        return 0;
    }

    const int inner_cols = cols - 2;
    for (int r = 1; r < rows - 1; ++r) {
        const float *top = grid + (r - 1) * stride;
        const float *mid = grid + r * stride;
        const float *bot = grid + (r + 1) * stride;

        int c = 1;
        int remaining = inner_cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vfloat32m1_t t0 = __riscv_vle32_v_f32m1(top + c - 1, vl);
            vfloat32m1_t t1 = __riscv_vle32_v_f32m1(top + c, vl);
            vfloat32m1_t t2 = __riscv_vle32_v_f32m1(top + c + 1, vl);
            vfloat32m1_t m0 = __riscv_vle32_v_f32m1(mid + c - 1, vl);
            vfloat32m1_t m1 = __riscv_vle32_v_f32m1(mid + c, vl);
            vfloat32m1_t m2 = __riscv_vle32_v_f32m1(mid + c + 1, vl);
            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(bot + c - 1, vl);
            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(bot + c, vl);
            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(bot + c + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(t0, t1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);

            const vbool32_t m = __riscv_vmfge_vf_f32m1_b32(sum, threshold, vl);
            const size_t hits = __riscv_vcpop_m_b32(m, vl);

            if (hits) {
                if (count < max_indices) {
                    int avail = max_indices - count;
                    int store_count = (hits < (size_t)avail) ? (int)hits : avail;
                    if (store_count > 0) {
                        const uint32_t base = (uint32_t)(r * cols + c);
                        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        const vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, base, vl);
                        const vuint32m1_t vcmp = __riscv_vcompress_vm_u32m1(vcol, m, vl);
                        const size_t vl_store = __riscv_vsetvl_e32m1((size_t)store_count);
                        __riscv_vse32_v_u32m1((uint32_t *)(indices + count), vcmp, vl_store);
                    }
                }
                count += (int)hits;
            }

            c += (int)vl;
            remaining -= (int)vl;
        }
    }

    return count;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3891
 * Dataset record id: teacher::codenet_94c7b7738580f0e5_variant_b::grounded_direct_v1
 * sample_id: codenet_94c7b7738580f0e5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
double block_stencil_recurrence(const float *src, float *dst, int rows, int cols, int block_h, int block_w) {
    if (!src || !dst || rows < 3 || cols < 3 || block_h <= 0 || block_w <= 0) {
        return 0.0;
    }

    double checksum = 0.0;
    int br = 1;

    while (br < rows - 1) {
        int bc = 1;
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        while (bc < cols - 1) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                float carry_prev = src[r * cols + c - 1];
                float carry_acc = src[r * cols + c];

                while (c < c_end) {
                    int idx = r * cols + c;
                    float center = src[idx];
                    float neighborhood = src[idx - cols] + src[idx + cols] + src[idx - 1] + src[idx + 1];
                    float next_val = center * 0.5f + neighborhood * 0.125f;

                    carry_acc = carry_acc + 0.5f * carry_prev;
                    carry_prev = next_val;

                    dst[idx] = 0.7f * next_val + 0.3f * carry_acc;
                    checksum += dst[idx];
                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double block_stencil_recurrence(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows < 3 || cols < 3 || block_h <= 0 || block_w <= 0) {
        return 0.0;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vchecksum = vzero;

    int br = 1;
    while (br < rows - 1) {
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        int bc = 1;
        while (bc < cols - 1) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; r += (int)vlmax) {
                int rem_rows = r_end - r;
                size_t chunk_rows = (rem_rows < (int)vlmax) ? (size_t)rem_rows : vlmax;
                vbool32_t mrow = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk_rows, vlmax);

                const float *row_src = src + (size_t)r * (size_t)cols;
                float *row_dst = dst + (size_t)r * (size_t)cols;

                vfloat32m1_t v_carry_prev = __riscv_vlse32_v_f32m1_m(mrow, row_src + (bc - 1), stride_bytes, vlmax);
                vfloat32m1_t v_carry_acc = __riscv_vlse32_v_f32m1_m(mrow, row_src + bc, stride_bytes, vlmax);
                v_carry_prev = __riscv_vmerge_vvm_f32m1(vzero, v_carry_prev, mrow, vlmax);
                v_carry_acc = __riscv_vmerge_vvm_f32m1(vzero, v_carry_acc, mrow, vlmax);

                for (int c = bc; c < c_end; ++c) {
                    const float *base = row_src + c;

                    vfloat32m1_t v_center = __riscv_vlse32_v_f32m1_m(mrow, base, stride_bytes, vlmax);
                    vfloat32m1_t v_top = __riscv_vlse32_v_f32m1_m(mrow, base - cols, stride_bytes, vlmax);
                    vfloat32m1_t v_bottom = __riscv_vlse32_v_f32m1_m(mrow, base + cols, stride_bytes, vlmax);
                    vfloat32m1_t v_left = __riscv_vlse32_v_f32m1_m(mrow, base - 1, stride_bytes, vlmax);
                    vfloat32m1_t v_right = __riscv_vlse32_v_f32m1_m(mrow, base + 1, stride_bytes, vlmax);

                    v_center = __riscv_vmerge_vvm_f32m1(vzero, v_center, mrow, vlmax);
                    v_top = __riscv_vmerge_vvm_f32m1(vzero, v_top, mrow, vlmax);
                    v_bottom = __riscv_vmerge_vvm_f32m1(vzero, v_bottom, mrow, vlmax);
                    v_left = __riscv_vmerge_vvm_f32m1(vzero, v_left, mrow, vlmax);
                    v_right = __riscv_vmerge_vvm_f32m1(vzero, v_right, mrow, vlmax);

                    vfloat32m1_t v_neigh = __riscv_vfadd_vv_f32m1(v_top, v_bottom, vlmax);
                    v_neigh = __riscv_vfadd_vv_f32m1(v_neigh, v_left, vlmax);
                    v_neigh = __riscv_vfadd_vv_f32m1(v_neigh, v_right, vlmax);

                    vfloat32m1_t v_next = __riscv_vfmul_vf_f32m1(v_center, 0.5f, vlmax);
                    vfloat32m1_t v_neigh_scaled = __riscv_vfmul_vf_f32m1(v_neigh, 0.125f, vlmax);
                    v_next = __riscv_vfadd_vv_f32m1(v_next, v_neigh_scaled, vlmax);

                    vfloat32m1_t v_prev_scaled = __riscv_vfmul_vf_f32m1(v_carry_prev, 0.5f, vlmax);
                    v_carry_acc = __riscv_vfadd_vv_f32m1(v_carry_acc, v_prev_scaled, vlmax);
                    v_carry_prev = v_next;

                    vfloat32m1_t v_out = __riscv_vfmul_vf_f32m1(v_next, 0.7f, vlmax);
                    vfloat32m1_t v_acc_scaled = __riscv_vfmul_vf_f32m1(v_carry_acc, 0.3f, vlmax);
                    v_out = __riscv_vfadd_vv_f32m1(v_out, v_acc_scaled, vlmax);

                    __riscv_vsse32_v_f32m1_m(mrow, row_dst + c, stride_bytes, v_out, vlmax);

                    vfloat32m1_t v_out_masked = __riscv_vmerge_vvm_f32m1(vzero, v_out, mrow, vlmax);
                    vchecksum = __riscv_vfadd_vv_f32m1(vchecksum, v_out_masked, vlmax);
                }
            }

            bc += block_w;
        }

        br += block_h;
    }

    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vchecksum, vzero, vlmax);
    float sumf = __riscv_vfmv_f_s_f32m1_f32(vsum);
    return (double)sumf;
}

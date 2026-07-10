/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1318
 * Dataset record id: teacher::codenet_2f08c96180b2694f_variant_b::grounded_direct_v1
 * sample_id: codenet_2f08c96180b2694f_variant_b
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
int smooth_matrix_blocks(const float *src, float *dst, int rows, int cols,
                         int src_stride, int dst_stride,
                         int block_h, int block_w, float threshold)
{
    int changed = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        const float *in_row = src + r * src_stride;
        float *out_row = dst + r * dst_stride;
        while (c < cols) {
            out_row[c] = in_row[c];
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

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

            r = br;
            while (r < r_end) {
                const float *up = src + (r - 1) * src_stride;
                const float *mid = src + r * src_stride;
                const float *down = src + (r + 1) * src_stride;
                float *out = dst + r * dst_stride;

                int c = bc;
                while (c < c_end) {
                    float center = mid[c];
                    float sum =
                        up[c - 1] + up[c] + up[c + 1] +
                        mid[c - 1] + center + mid[c + 1] +
                        down[c - 1] + down[c] + down[c + 1];
                    float filtered = (sum + center) * 0.1f;
                    out[c] = filtered;

                    float d = filtered - center;
                    if (d > threshold || d < -threshold) {
                        changed++;
                    }
                    c++;
                }
                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_blocks(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int block_h, int block_w, float threshold)
{
    int changed = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    for (int r = 0; r < rows; r++) {
        const float *in_row = src + r * src_stride;
        float *out_row = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(in_row + c, vl);
            __riscv_vse32_v_f32m1(out_row + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; r++) {
                const float *up = src + (r - 1) * src_stride;
                const float *mid = src + r * src_stride;
                const float *down = src + (r + 1) * src_stride;
                float *out = dst + r * dst_stride;

                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    vfloat32m1_t v_up_m1 = __riscv_vle32_v_f32m1(up + c - 1, vl);
                    vfloat32m1_t v_up_0  = __riscv_vle32_v_f32m1(up + c, vl);
                    vfloat32m1_t v_up_p1 = __riscv_vle32_v_f32m1(up + c + 1, vl);

                    vfloat32m1_t v_mid_m1 = __riscv_vle32_v_f32m1(mid + c - 1, vl);
                    vfloat32m1_t v_center = __riscv_vle32_v_f32m1(mid + c, vl);
                    vfloat32m1_t v_mid_p1 = __riscv_vle32_v_f32m1(mid + c + 1, vl);

                    vfloat32m1_t v_down_m1 = __riscv_vle32_v_f32m1(down + c - 1, vl);
                    vfloat32m1_t v_down_0  = __riscv_vle32_v_f32m1(down + c, vl);
                    vfloat32m1_t v_down_p1 = __riscv_vle32_v_f32m1(down + c + 1, vl);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(v_up_m1, v_up_0, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v_up_p1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v_mid_m1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v_center, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v_mid_p1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v_down_m1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v_down_0, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v_down_p1, vl);

                    vfloat32m1_t tmp = __riscv_vfadd_vv_f32m1(sum, v_center, vl);
                    vfloat32m1_t filtered = __riscv_vfmul_vf_f32m1(tmp, 0.1f, vl);

                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(filtered, v_center, vl);
                    vfloat32m1_t vabsdiff = __riscv_vfabs_v_f32m1(vdiff, vl);
                    vbool32_t m_changed = __riscv_vmfgt_vf_f32m1_b32(vabsdiff, threshold, vl);
                    vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero_i32, 1, m_changed, vl);
                    vchg = __riscv_vadd_vv_i32m1(vchg, vinc, vl);

                    __riscv_vse32_v_f32m1(out + c, filtered, vl);

                    c += (int)vl;
                }
            }
        }
    }

    {
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vchg, vzero_i32, vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        changed = (int)sum;
    }

    return changed;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5509
 * Dataset record id: teacher::codenet_dac8dd6dbbd302ab_variant_b::grounded_direct_v1
 * sample_id: codenet_dac8dd6dbbd302ab_variant_b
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
int count_histogram_similar_blocks(
    const unsigned char *mat_a,
    const unsigned char *mat_b,
    int rows,
    int cols,
    int stride_a,
    int stride_b,
    int block_h,
    int block_w,
    int max_hist_diff)
{
    if (!mat_a || !mat_b || rows <= 0 || cols <= 0 ||
        stride_a < cols || stride_b < cols ||
        block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int matched = 0;

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            int cnt_a[256];
            int cnt_b[256];

            for (int v = 0; v < 256; ++v) {
                cnt_a[v] = 0;
                cnt_b[v] = 0;
            }

            for (int r = 0; r < block_h; ++r) {
                const unsigned char *row_a = mat_a + (br + r) * stride_a + bc;
                const unsigned char *row_b = mat_b + (br + r) * stride_b + bc;

                for (int c = 0; c < block_w; ++c) {
                    cnt_a[row_a[c]]++;
                    cnt_b[row_b[c]]++;
                }
            }

            int hist_diff = 0;
            for (int v = 0; v < 256; ++v) {
                int d = cnt_a[v] - cnt_b[v];
                hist_diff += (d < 0) ? -d : d;
                if (hist_diff > max_hist_diff) {
                    break;
                }
            }

            if (hist_diff <= max_hist_diff) {
                matched++;
            }
        }
    }

    return matched;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_histogram_similar_blocks(const unsigned char *mat_a, const unsigned char *mat_b, int rows, int cols, int stride_a, int stride_b, int block_h, int block_w, int max_hist_diff)
{
    if (!mat_a || !mat_b || rows <= 0 || cols <= 0 ||
        stride_a < cols || stride_b < cols ||
        block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int matched = 0;

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            int cnt_a[256];
            int cnt_b[256];

            for (int v = 0; v < 256; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - v));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(&cnt_a[v], vz, vl);
                __riscv_vse32_v_i32m1(&cnt_b[v], vz, vl);
                v += (int)vl;
            }

            for (int r = 0; r < block_h; ++r) {
                const unsigned char *row_a = mat_a + (br + r) * stride_a + bc;
                const unsigned char *row_b = mat_b + (br + r) * stride_b + bc;

                for (int c = 0; c < block_w; ++c) {
                    cnt_a[(int)row_a[c]]++;
                    cnt_b[(int)row_b[c]]++;
                }
            }

            int hist_diff;
            {
                size_t vl = __riscv_vsetvl_e32m1(256);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vacc = vzero;

                for (int v = 0; v < 256; v += (int)vl) {
                    int chunk = 256 - v;
                    vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (size_t)chunk, vl);

                    vint32m1_t va = __riscv_vle32_v_i32m1_m(mask, &cnt_a[v], vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1_m(mask, &cnt_b[v], vl);
                    vint32m1_t vd = __riscv_vsub_vv_i32m1(va, vb, vl);
                    vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vd, vl);
                    vint32m1_t vabs = __riscv_vmax_vv_i32m1(vd, vneg, vl);
                    vacc = __riscv_vadd_vv_i32m1_m(mask, vacc, vabs, vl);
                }

                vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                hist_diff = __riscv_vmv_x_s_i32m1_i32(vtotal);
            }

            if (hist_diff <= max_hist_diff) {
                matched++;
            }
        }
    }

    return matched;
}

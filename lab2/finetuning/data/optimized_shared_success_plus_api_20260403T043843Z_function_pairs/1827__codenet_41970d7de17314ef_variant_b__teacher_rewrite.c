/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1827
 * Dataset record id: teacher::codenet_41970d7de17314ef_variant_b::grounded_direct_v1
 * sample_id: codenet_41970d7de17314ef_variant_b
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
int neighborhood_hist_overlap(int rows, int cols, const int matrix[rows][cols], int bins, int bias)
{
    int even_hist[64] = {0};
    int odd_hist[64] = {0};
    int overlap = 0;
    int strong_edges = 0;

    if (rows < 3 || cols < 3 || bins <= 0) {
        return 0;
    }
    if (bins > 64) {
        bins = 64;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood = matrix[r - 1][c] + matrix[r + 1][c] + matrix[r][c - 1] + matrix[r][c + 1];
            int center = matrix[r][c];
            int bucket = (center * 3 + neighborhood + bias) % bins;
            if (bucket < 0) {
                bucket += bins;
            }

            if (((r + c) & 1) == 0) {
                even_hist[bucket] += 1;
            } else {
                odd_hist[bucket] += 1;
            }

            if (neighborhood > center * 4) {
                strong_edges += 1;
            }
        }
    }

    for (int i = 0; i < bins; ++i) {
        overlap += (even_hist[i] < odd_hist[i]) ? even_hist[i] : odd_hist[i];
    }

    return overlap - strong_edges;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_hist_overlap(int rows, int cols, const int matrix[rows][cols], int bins, int bias)
{
    int even_hist[64] = {0};
    int odd_hist[64] = {0};
    int overlap = 0;

    if (rows < 3 || cols < 3 || bins <= 0) {
        return 0;
    }
    if (bins > 64) {
        bins = 64;
    }

    const int inner_cols = cols - 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);
    vint32m1_t vstrong_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *north = matrix[r - 1];
        const int *mid = matrix[r];
        const int *south = matrix[r + 1];

        int c = 1;
        int remaining = inner_cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v_north = __riscv_vle32_v_i32m1((const int32_t *)(north + c), vl);
            vint32m1_t v_south = __riscv_vle32_v_i32m1((const int32_t *)(south + c), vl);
            vint32m1_t v_west = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
            vint32m1_t v_east = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);
            vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);

            vint32m1_t v_nei = __riscv_vadd_vv_i32m1(v_north, v_south, vl);
            v_nei = __riscv_vadd_vv_i32m1(v_nei, __riscv_vadd_vv_i32m1(v_west, v_east, vl), vl);

            vint32m1_t v_center4 = __riscv_vmul_vx_i32m1(v_center, 4, vl);
            vbool32_t m_strong = __riscv_vmsgt_vv_i32m1_b32(v_nei, v_center4, vl);
            vint32m1_t vstrong_inc = __riscv_vmv_v_x_i32m1(0, vl);
            vstrong_inc = __riscv_vmerge_vxm_i32m1(vstrong_inc, 1, m_strong, vl);
            vstrong_acc = __riscv_vadd_vv_i32m1(vstrong_acc, vstrong_inc, vl);

            vint32m1_t v_center3 = __riscv_vmul_vx_i32m1(v_center, 3, vl);
            vint32m1_t v_bucket_num = __riscv_vadd_vv_i32m1(v_center3, v_nei, vl);
            v_bucket_num = __riscv_vadd_vx_i32m1(v_bucket_num, bias, vl);

            vint32m1_t v_bucket = __riscv_vrem_vx_i32m1(v_bucket_num, bins, vl);
            vbool32_t m_bneg = __riscv_vmslt_vx_i32m1_b32(v_bucket, 0, vl);
            vint32m1_t v_bucket_plus = __riscv_vadd_vx_i32m1(v_bucket, bins, vl);
            v_bucket = __riscv_vmerge_vvm_i32m1(v_bucket, v_bucket_plus, m_bneg, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vlane_par = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t m_even_lane = __riscv_vmseq_vx_u32m1_b32(vlane_par, (unsigned)((r + c) & 1), vl);

            for (int k = 0; k < bins; ++k) {
                vbool32_t m_k = __riscv_vmseq_vx_i32m1_b32(v_bucket, k, vl);
                int cnt_total = (int)__riscv_vcpop_m_b32(m_k, vl);
                vbool32_t m_even_k = __riscv_vmand_mm_b32(m_k, m_even_lane, vl);
                int cnt_even = (int)__riscv_vcpop_m_b32(m_even_k, vl);
                even_hist[k] += cnt_even;
                odd_hist[k] += cnt_total - cnt_even;
            }

            c += (int)vl;
            remaining -= (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vstrong_acc, vzero, vlmax);
    int strong_edges = __riscv_vmv_x_s_i32m1_i32(vred);

    for (int i = 0; i < bins; ++i) {
        overlap += (even_hist[i] < odd_hist[i]) ? even_hist[i] : odd_hist[i];
    }

    return overlap - strong_edges;
}

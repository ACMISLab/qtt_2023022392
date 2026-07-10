/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1076
 * Dataset record id: teacher::codenet_25f514fc3a37e4f0_variant_b::grounded_direct_v1
 * sample_id: codenet_25f514fc3a37e4f0_variant_b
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
int score_increasing_subchains_by_block(const int *matrix, int rows, int cols, int stride,
                                        int block_h, int block_w, int *scores) {
    if (matrix == 0 || scores == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_count = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int cells = (r_end - br) * (c_end - bc);
            int values[cells];
            int idx = 0;

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride;
                for (int c = bc; c < c_end; ++c) {
                    values[idx++] = row_ptr[c];
                }
            }

            int dp_len[cells];
            long long dp_sum[cells];
            int best_len = 0;
            long long best_sum = 0;

            for (int i = 0; i < cells; ++i) {
                dp_len[i] = 1;
                dp_sum[i] = values[i];

                for (int j = 0; j < i; ++j) {
                    if (values[i] > values[j]) {
                        int cand_len = dp_len[j] + 1;
                        long long cand_sum = dp_sum[j] + values[i];
                        if (cand_len > dp_len[i] || (cand_len == dp_len[i] && cand_sum > dp_sum[i])) {
                            dp_len[i] = cand_len;
                            dp_sum[i] = cand_sum;
                        }
                    }
                }

                if (dp_len[i] > best_len || (dp_len[i] == best_len && dp_sum[i] > best_sum)) {
                    best_len = dp_len[i];
                    best_sum = dp_sum[i];
                }
            }

            long long score = best_sum + (long long)best_len * best_len;
            if (score > 2147483647LL) {
                score = 2147483647LL;
            } else if (score < -2147483648LL) {
                score = -2147483648LL;
            }

            scores[block_count++] = (int)score;
        }
    }

    return block_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_increasing_subchains_by_block(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int *scores)
{
    if (matrix == 0 || scores == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_count = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int cells = (r_end - br) * (c_end - bc);
            int values[cells];
            int idx = 0;

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride + bc;
                int width = c_end - bc;
                for (int c = 0; c < width; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
                    vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    __riscv_vse32_v_i32m1(values + idx, vrow, vl);
                    c += (int)vl;
                    idx += (int)vl;
                }
            }

            int dp_len[cells];
            long long dp_sum[cells];
            int best_len = 0;
            long long best_sum = 0;

            const size_t vl = __riscv_vsetvl_e32m1((size_t)cells);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vint32m1_t vmin32 = __riscv_vmv_v_x_i32m1((int32_t)0x80000000u, vl);
            const vint64m2_t vmin64 = __riscv_vmv_v_x_i64m2((long long)(-9223372036854775807LL - 1LL), vl);
            const vint64m1_t vmin64_s = __riscv_vmv_v_x_i64m1((long long)(-9223372036854775807LL - 1LL), vl);

            for (int i = 0; i < cells; ++i) {
                const int vi = values[i];
                vint32m1_t vbest_len = __riscv_vmv_v_x_i32m1(1, vl);
                vint64m2_t vbest_sum = __riscv_vmv_v_x_i64m2((long long)vi, vl);

                for (int j = 0; j < i; j += (int)vl) {
                    const int remaining = i - j;
                    const vbool32_t m_active =
                        __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

                    const vint32m1_t vvals = __riscv_vle32_v_i32m1_m(m_active, values + j, vl);
                    const vint32m1_t vlen = __riscv_vle32_v_i32m1_m(m_active, dp_len + j, vl);
                    const vint64m2_t vsum =
                        __riscv_vle64_v_i64m2_m(m_active, (const int64_t *)(dp_sum + j), vl);

                    const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vvals, vi, vl);
                    const vbool32_t m_eligible = __riscv_vmand_mm_b32(m_active, m_lt, vl);

                    const vint32m1_t vcand_len = __riscv_vadd_vx_i32m1(vlen, 1, vl);
                    const vint64m2_t vcand_sum = __riscv_vadd_vx_i64m2(vsum, (long long)vi, vl);

                    const vbool32_t m_len_gt =
                        __riscv_vmsgt_vv_i32m1_b32(vcand_len, vbest_len, vl);
                    const vbool32_t m_len_eq =
                        __riscv_vmseq_vv_i32m1_b32(vcand_len, vbest_len, vl);
                    const vbool32_t m_sum_gt =
                        __riscv_vmsgt_vv_i64m2_b32(vcand_sum, vbest_sum, vl);

                    const vbool32_t m_eq_sum_gt = __riscv_vmand_mm_b32(m_len_eq, m_sum_gt, vl);
                    const vbool32_t m_update = __riscv_vmor_mm_b32(m_len_gt, m_eq_sum_gt, vl);
                    const vbool32_t m_do = __riscv_vmand_mm_b32(m_eligible, m_update, vl);

                    vbest_len = __riscv_vmerge_vvm_i32m1(vbest_len, vcand_len, m_do, vl);
                    vbest_sum = __riscv_vmerge_vvm_i64m2(vbest_sum, vcand_sum, m_do, vl);
                }

                const int cur_len = (int)__riscv_vmv_x_s_i32m1_i32(
                    __riscv_vredmax_vs_i32m1_i32m1(vbest_len, vmin32, vl));

                const vbool32_t m_len_best = __riscv_vmseq_vx_i32m1_b32(vbest_len, cur_len, vl);
                const vint64m2_t vmasked_sum = __riscv_vmerge_vvm_i64m2(vmin64, vbest_sum, m_len_best, vl);
                const long long cur_sum = (long long)__riscv_vmv_x_s_i64m1_i64(
                    __riscv_vredmax_vs_i64m2_i64m1(vmasked_sum, vmin64_s, vl));

                dp_len[i] = cur_len;
                dp_sum[i] = cur_sum;

                if (cur_len > best_len || (cur_len == best_len && cur_sum > best_sum)) {
                    best_len = cur_len;
                    best_sum = cur_sum;
                }
            }

            long long score = best_sum + (long long)best_len * best_len;
            if (score > 2147483647LL) {
                score = 2147483647LL;
            } else if (score < -2147483648LL) {
                score = -2147483648LL;
            }

            scores[block_count++] = (int)score;
        }
    }

    return block_count;
}

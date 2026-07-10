/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6462
 * Dataset record id: teacher::codenet_158660033f9a0004_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_158660033f9a0004_variant_b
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
int select_next_cell_by_local_cost(const int *cost, const unsigned char *visited, int rows, int cols, int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0) return -1;
    if (block_h <= 0) block_h = 1;
    if (block_w <= 0) block_w = 1;

    int best_index = -1;
    int best_score = 0;
    int found = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    if (visited[idx] != 0) continue;

                    int neigh_sum = 0;
                    int neigh_cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) continue;

                        int base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) continue;

                            int nidx = base + nc;
                            if (visited[nidx] == 0) {
                                neigh_sum += cost[nidx];
                                ++neigh_cnt;
                            }
                        }
                    }

                    int local_avg = (neigh_cnt > 0) ? (neigh_sum / neigh_cnt) : cost[idx];
                    int score = cost[idx] * 3 + local_avg;

                    if (!found || score < best_score || (score == best_score && idx < best_index)) {
                        found = 1;
                        best_score = score;
                        best_index = idx;
                    }
                }
            }
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_next_cell_by_local_cost(const int *cost, const unsigned char *visited, int rows, int cols, int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0) return -1;
    if (block_h <= 0) block_h = 1;
    if (block_w <= 0) block_w = 1;

    int best_index = -1;
    int best_score = 0;
    int found = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                if (r == 0 || r == rows - 1) {
                    for (int c = bc; c < c_end; ++c) {
                        int idx = row_base + c;
                        if (visited[idx] != 0) continue;

                        int neigh_sum = 0;
                        int neigh_cnt = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = r + dr;
                            if (nr < 0 || nr >= rows) continue;
                            int base = nr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = c + dc;
                                if (nc < 0 || nc >= cols) continue;
                                int nidx = base + nc;
                                if (visited[nidx] == 0) {
                                    neigh_sum += cost[nidx];
                                    ++neigh_cnt;
                                }
                            }
                        }

                        int local_avg = (neigh_cnt > 0) ? (neigh_sum / neigh_cnt) : cost[idx];
                        int score = cost[idx] * 3 + local_avg;
                        if (!found || score < best_score || (score == best_score && idx < best_index)) {
                            found = 1;
                            best_score = score;
                            best_index = idx;
                        }
                    }
                    continue;
                }

                int scalar_c = bc;
                for (; scalar_c < c_end; ++scalar_c) {
                    if (scalar_c == 0 || scalar_c == cols - 1) {
                        int idx = row_base + scalar_c;
                        if (visited[idx] != 0) continue;

                        int neigh_sum = 0;
                        int neigh_cnt = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = r + dr;
                            if (nr < 0 || nr >= rows) continue;
                            int base = nr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = scalar_c + dc;
                                if (nc < 0 || nc >= cols) continue;
                                int nidx = base + nc;
                                if (visited[nidx] == 0) {
                                    neigh_sum += cost[nidx];
                                    ++neigh_cnt;
                                }
                            }
                        }

                        int local_avg = (neigh_cnt > 0) ? (neigh_sum / neigh_cnt) : cost[idx];
                        int score = cost[idx] * 3 + local_avg;
                        if (!found || score < best_score || (score == best_score && idx < best_index)) {
                            found = 1;
                            best_score = score;
                            best_index = idx;
                        }
                    } else {
                        break;
                    }
                }

                int vec_start = scalar_c;
                if (vec_start < 1) vec_start = 1;
                int vec_end = c_end;
                if (vec_end > cols - 1) vec_end = cols - 1;

                int vec_len = vec_end - vec_start;
                if (vec_len > 0) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)vec_len);
                    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                    vint32m4_t vbest_s = __riscv_vmv_v_x_i32m4(0x7fffffff, vl);
                    vuint32m4_t vbest_i = __riscv_vmv_v_x_u32m4(0xffffffffu, vl);

                    int last_c = vec_end - (int)vl;
                    for (int c = vec_start; c < last_c; c += (int)vl) {
                        const unsigned char *vis_m1 = visited + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols + c;
                        const unsigned char *vis_0 = visited + (ptrdiff_t)r * (ptrdiff_t)cols + c;
                        const unsigned char *vis_p1 = visited + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols + c;

                        vuint8m1_t vm1_l = __riscv_vle8_v_u8m1(vis_m1 - 1, vl);
                        vuint8m1_t vm1_c = __riscv_vle8_v_u8m1(vis_m1, vl);
                        vuint8m1_t vm1_r = __riscv_vle8_v_u8m1(vis_m1 + 1, vl);

                        vuint8m1_t v0_l = __riscv_vle8_v_u8m1(vis_0 - 1, vl);
                        vuint8m1_t v0_c = __riscv_vle8_v_u8m1(vis_0, vl);
                        vuint8m1_t v0_r = __riscv_vle8_v_u8m1(vis_0 + 1, vl);

                        vuint8m1_t vp1_l = __riscv_vle8_v_u8m1(vis_p1 - 1, vl);
                        vuint8m1_t vp1_c = __riscv_vle8_v_u8m1(vis_p1, vl);
                        vuint8m1_t vp1_r = __riscv_vle8_v_u8m1(vis_p1 + 1, vl);

                        vbool8_t mm1_l = __riscv_vmseq_vx_u8m1_b8(vm1_l, 0, vl);
                        vbool8_t mm1_c = __riscv_vmseq_vx_u8m1_b8(vm1_c, 0, vl);
                        vbool8_t mm1_r = __riscv_vmseq_vx_u8m1_b8(vm1_r, 0, vl);

                        vbool8_t m0_l = __riscv_vmseq_vx_u8m1_b8(v0_l, 0, vl);
                        vbool8_t m0_c = __riscv_vmseq_vx_u8m1_b8(v0_c, 0, vl);
                        vbool8_t m0_r = __riscv_vmseq_vx_u8m1_b8(v0_r, 0, vl);

                        vbool8_t mp1_l = __riscv_vmseq_vx_u8m1_b8(vp1_l, 0, vl);
                        vbool8_t mp1_c = __riscv_vmseq_vx_u8m1_b8(vp1_c, 0, vl);
                        vbool8_t mp1_r = __riscv_vmseq_vx_u8m1_b8(vp1_r, 0, vl);

                        const int32_t *cost_m1 = (const int32_t *)(cost + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols + c);
                        const int32_t *cost_0 = (const int32_t *)(cost + (ptrdiff_t)r * (ptrdiff_t)cols + c);
                        const int32_t *cost_p1 = (const int32_t *)(cost + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols + c);

                        vint32m4_t sum = __riscv_vmv_v_x_i32m4(0, vl);
                        vint32m4_t cnt = __riscv_vmv_v_x_i32m4(0, vl);
                        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

                        vint32m4_t cm1_l = __riscv_vle32_v_i32m4(cost_m1 - 1, vl);
                        vint32m4_t cm1_c = __riscv_vle32_v_i32m4(cost_m1, vl);
                        vint32m4_t cm1_r = __riscv_vle32_v_i32m4(cost_m1 + 1, vl);
                        vint32m4_t c0_l = __riscv_vle32_v_i32m4(cost_0 - 1, vl);
                        vint32m4_t c0_c = __riscv_vle32_v_i32m4(cost_0, vl);
                        vint32m4_t c0_r = __riscv_vle32_v_i32m4(cost_0 + 1, vl);
                        vint32m4_t cp1_l = __riscv_vle32_v_i32m4(cost_p1 - 1, vl);
                        vint32m4_t cp1_c = __riscv_vle32_v_i32m4(cost_p1, vl);
                        vint32m4_t cp1_r = __riscv_vle32_v_i32m4(cost_p1 + 1, vl);

                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cm1_l, mm1_l, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cm1_c, mm1_c, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cm1_r, mm1_r, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, c0_l, m0_l, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, c0_c, m0_c, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, c0_r, m0_r, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cp1_l, mp1_l, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cp1_c, mp1_c, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cp1_r, mp1_r, vl), vl);

                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mm1_l, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mm1_c, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mm1_r, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, m0_l, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, m0_c, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, m0_r, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mp1_l, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mp1_c, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mp1_r, vl), vl);

                        vbool8_t m_cnt0 = __riscv_vmseq_vx_i32m4_b8(cnt, 0, vl);
                        cnt = __riscv_vmerge_vxm_i32m4(cnt, 1, m_cnt0, vl);
                        vint32m4_t local_avg = __riscv_vdiv_vv_i32m4(sum, cnt, vl);

                        vint32m4_t doubled = __riscv_vadd_vv_i32m4(c0_c, c0_c, vl);
                        vint32m4_t tripled = __riscv_vadd_vv_i32m4(doubled, c0_c, vl);
                        vint32m4_t score = __riscv_vadd_vv_i32m4(tripled, local_avg, vl);

                        vuint32m4_t idx = __riscv_vadd_vx_u32m4(vid, (uint32_t)(row_base + c), vl);

                        vbool8_t m_lt = __riscv_vmslt_vv_i32m4_b8(score, vbest_s, vl);
                        vbool8_t m_eq = __riscv_vmseq_vv_i32m4_b8(score, vbest_s, vl);
                        vbool8_t m_idx_lt = __riscv_vmsltu_vv_u32m4_b8(idx, vbest_i, vl);
                        vbool8_t m_tie = __riscv_vmand_mm_b8(m_eq, m_idx_lt, vl);
                        vbool8_t m_upd = __riscv_vmor_mm_b8(m_lt, m_tie, vl);
                        m_upd = __riscv_vmand_mm_b8(m_upd, m0_c, vl);

                        vbest_s = __riscv_vmerge_vvm_i32m4(vbest_s, score, m_upd, vl);
                        vbest_i = __riscv_vmerge_vvm_u32m4(vbest_i, idx, m_upd, vl);
                    }

                    if (last_c != vec_start) {
                        int c = last_c;
                        const unsigned char *vis_m1 = visited + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols + c;
                        const unsigned char *vis_0 = visited + (ptrdiff_t)r * (ptrdiff_t)cols + c;
                        const unsigned char *vis_p1 = visited + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols + c;

                        vuint8m1_t vm1_l = __riscv_vle8_v_u8m1(vis_m1 - 1, vl);
                        vuint8m1_t vm1_c = __riscv_vle8_v_u8m1(vis_m1, vl);
                        vuint8m1_t vm1_r = __riscv_vle8_v_u8m1(vis_m1 + 1, vl);

                        vuint8m1_t v0_l = __riscv_vle8_v_u8m1(vis_0 - 1, vl);
                        vuint8m1_t v0_c = __riscv_vle8_v_u8m1(vis_0, vl);
                        vuint8m1_t v0_r = __riscv_vle8_v_u8m1(vis_0 + 1, vl);

                        vuint8m1_t vp1_l = __riscv_vle8_v_u8m1(vis_p1 - 1, vl);
                        vuint8m1_t vp1_c = __riscv_vle8_v_u8m1(vis_p1, vl);
                        vuint8m1_t vp1_r = __riscv_vle8_v_u8m1(vis_p1 + 1, vl);

                        vbool8_t mm1_l = __riscv_vmseq_vx_u8m1_b8(vm1_l, 0, vl);
                        vbool8_t mm1_c = __riscv_vmseq_vx_u8m1_b8(vm1_c, 0, vl);
                        vbool8_t mm1_r = __riscv_vmseq_vx_u8m1_b8(vm1_r, 0, vl);

                        vbool8_t m0_l = __riscv_vmseq_vx_u8m1_b8(v0_l, 0, vl);
                        vbool8_t m0_c = __riscv_vmseq_vx_u8m1_b8(v0_c, 0, vl);
                        vbool8_t m0_r = __riscv_vmseq_vx_u8m1_b8(v0_r, 0, vl);

                        vbool8_t mp1_l = __riscv_vmseq_vx_u8m1_b8(vp1_l, 0, vl);
                        vbool8_t mp1_c = __riscv_vmseq_vx_u8m1_b8(vp1_c, 0, vl);
                        vbool8_t mp1_r = __riscv_vmseq_vx_u8m1_b8(vp1_r, 0, vl);

                        const int32_t *cost_m1 = (const int32_t *)(cost + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols + c);
                        const int32_t *cost_0 = (const int32_t *)(cost + (ptrdiff_t)r * (ptrdiff_t)cols + c);
                        const int32_t *cost_p1 = (const int32_t *)(cost + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols + c);

                        vint32m4_t sum = __riscv_vmv_v_x_i32m4(0, vl);
                        vint32m4_t cnt = __riscv_vmv_v_x_i32m4(0, vl);
                        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

                        vint32m4_t cm1_l = __riscv_vle32_v_i32m4(cost_m1 - 1, vl);
                        vint32m4_t cm1_c = __riscv_vle32_v_i32m4(cost_m1, vl);
                        vint32m4_t cm1_r = __riscv_vle32_v_i32m4(cost_m1 + 1, vl);
                        vint32m4_t c0_l = __riscv_vle32_v_i32m4(cost_0 - 1, vl);
                        vint32m4_t c0_c = __riscv_vle32_v_i32m4(cost_0, vl);
                        vint32m4_t c0_r = __riscv_vle32_v_i32m4(cost_0 + 1, vl);
                        vint32m4_t cp1_l = __riscv_vle32_v_i32m4(cost_p1 - 1, vl);
                        vint32m4_t cp1_c = __riscv_vle32_v_i32m4(cost_p1, vl);
                        vint32m4_t cp1_r = __riscv_vle32_v_i32m4(cost_p1 + 1, vl);

                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cm1_l, mm1_l, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cm1_c, mm1_c, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cm1_r, mm1_r, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, c0_l, m0_l, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, c0_c, m0_c, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, c0_r, m0_r, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cp1_l, mp1_l, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cp1_c, mp1_c, vl), vl);
                        sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vvm_i32m4(vzero, cp1_r, mp1_r, vl), vl);

                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mm1_l, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mm1_c, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mm1_r, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, m0_l, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, m0_c, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, m0_r, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mp1_l, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mp1_c, vl), vl);
                        cnt = __riscv_vadd_vv_i32m4(cnt, __riscv_vmerge_vxm_i32m4(vzero, 1, mp1_r, vl), vl);

                        vbool8_t m_cnt0 = __riscv_vmseq_vx_i32m4_b8(cnt, 0, vl);
                        cnt = __riscv_vmerge_vxm_i32m4(cnt, 1, m_cnt0, vl);
                        vint32m4_t local_avg = __riscv_vdiv_vv_i32m4(sum, cnt, vl);

                        vint32m4_t doubled = __riscv_vadd_vv_i32m4(c0_c, c0_c, vl);
                        vint32m4_t tripled = __riscv_vadd_vv_i32m4(doubled, c0_c, vl);
                        vint32m4_t score = __riscv_vadd_vv_i32m4(tripled, local_avg, vl);

                        vuint32m4_t idx = __riscv_vadd_vx_u32m4(vid, (uint32_t)(row_base + c), vl);

                        vbool8_t m_lt = __riscv_vmslt_vv_i32m4_b8(score, vbest_s, vl);
                        vbool8_t m_eq = __riscv_vmseq_vv_i32m4_b8(score, vbest_s, vl);
                        vbool8_t m_idx_lt = __riscv_vmsltu_vv_u32m4_b8(idx, vbest_i, vl);
                        vbool8_t m_tie = __riscv_vmand_mm_b8(m_eq, m_idx_lt, vl);
                        vbool8_t m_upd = __riscv_vmor_mm_b8(m_lt, m_tie, vl);
                        m_upd = __riscv_vmand_mm_b8(m_upd, m0_c, vl);

                        vbest_s = __riscv_vmerge_vvm_i32m4(vbest_s, score, m_upd, vl);
                        vbest_i = __riscv_vmerge_vvm_u32m4(vbest_i, idx, m_upd, vl);
                    }

                    vint32m1_t vminv = __riscv_vredmin_vs_i32m4_i32m1(vbest_s, __riscv_vmv_v_x_i32m1(0x7fffffff, 1), vl);
                    int min_score = __riscv_vmv_x_s_i32m1_i32(vminv);
                    if (min_score != 0x7fffffff) {
                        vbool8_t m_is_min = __riscv_vmseq_vx_i32m4_b8(vbest_s, min_score, vl);
                        vbool8_t m_not_min = __riscv_vmnot_m_b8(m_is_min, vl);
                        vuint32m4_t idx_masked = __riscv_vmerge_vxm_u32m4(vbest_i, 0xffffffffu, m_not_min, vl);
                        vuint32m1_t vmini = __riscv_vredminu_vs_u32m4_u32m1(idx_masked, __riscv_vmv_v_x_u32m1(0xffffffffu, 1), vl);
                        int idx = (int)__riscv_vmv_x_s_u32m1_u32(vmini);
                        if (!found || min_score < best_score || (min_score == best_score && idx < best_index)) {
                            found = 1;
                            best_score = min_score;
                            best_index = idx;
                        }
                    }
                }

                for (int c = vec_end; c < c_end; ++c) {
                    int idx = row_base + c;
                    if (visited[idx] != 0) continue;

                    int neigh_sum = 0;
                    int neigh_cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) continue;
                        int base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) continue;
                            int nidx = base + nc;
                            if (visited[nidx] == 0) {
                                neigh_sum += cost[nidx];
                                ++neigh_cnt;
                            }
                        }
                    }

                    int local_avg = (neigh_cnt > 0) ? (neigh_sum / neigh_cnt) : cost[idx];
                    int score = cost[idx] * 3 + local_avg;
                    if (!found || score < best_score || (score == best_score && idx < best_index)) {
                        found = 1;
                        best_score = score;
                        best_index = idx;
                    }
                }
            }
        }
    }

    return best_index;
}

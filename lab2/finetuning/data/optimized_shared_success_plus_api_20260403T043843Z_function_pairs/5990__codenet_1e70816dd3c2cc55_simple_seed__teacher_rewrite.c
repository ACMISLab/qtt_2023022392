/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5990
 * Dataset record id: teacher::codenet_1e70816dd3c2cc55_simple_seed::whitelist_strict_v1
 * sample_id: codenet_1e70816dd3c2cc55_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
void select_next_hw_from_pairs(const int *pairs, int n, const int hw[2], int ans[2]) {
    int H = hw[0];
    int W = hw[1];
    int target = H * H + W * W;
    int best = 2147483647;
    int found_exact = 0;
    ans[0] = 0;
    ans[1] = 0;
    for (int i = 0; i < n; ++i) {
        int h = pairs[2 * i];
        int w = pairs[2 * i + 1];
        int sum = h * h + w * w;
        int valid = w > h;
        int is_exact = valid && !found_exact && (sum == target) && (h > H);
        int is_better = valid && !found_exact && !is_exact && (target < sum) && (sum < best);
        int use = is_exact || is_better;
        ans[0] = use ? h : ans[0];
        ans[1] = use ? w : ans[1];
        best = use ? sum : best;
        found_exact = found_exact || is_exact;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void select_next_hw_from_pairs(const int *pairs, int n, const int hw[2], int ans[2])
{
    int H = hw[0];
    int W = hw[1];
    int target = H * H + W * W;

    ans[0] = 0;
    ans[1] = 0;

    if (n <= 0) return;

    const long stride_bytes = (long)2 * (long)sizeof(int32_t);

    int idx_exact = -1;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base_h = (const int32_t *)(pairs + 2 * i);
        const int32_t *base_w = (const int32_t *)(pairs + 2 * i + 1);
        vint32m1_t vh = __riscv_vlse32_v_i32m1(base_h, stride_bytes, vl);
        vint32m1_t vw = __riscv_vlse32_v_i32m1(base_w, stride_bytes, vl);

        vbool32_t m_valid = __riscv_vmslt_vv_i32m1_b32(vh, vw, vl);

        vint32m1_t vh2 = __riscv_vmul_vv_i32m1(vh, vh, vl);
        vint32m1_t vw2 = __riscv_vmul_vv_i32m1(vw, vw, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vh2, vw2, vl);

        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
        vbool32_t m_hgt = __riscv_vmsgt_vx_i32m1_b32(vh, H, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_valid, __riscv_vmand_mm_b32(m_eq, m_hgt, vl), vl);

        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            idx_exact = i + (int)first;
            break;
        }

        i += (int)vl;
    }

    if (idx_exact >= 0) {
        ans[0] = pairs[2 * idx_exact];
        ans[1] = pairs[2 * idx_exact + 1];
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const long long INF = 0x7fffffffffffffffLL;
    vint64m2_t vbest = __riscv_vmv_v_x_i64m2((long long)INF, vlmax);

    int processed = 0;
    while (processed < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - processed));
        const int32_t *base_h = (const int32_t *)(pairs + 2 * processed);
        const int32_t *base_w = (const int32_t *)(pairs + 2 * processed + 1);
        vint32m1_t vh = __riscv_vlse32_v_i32m1(base_h, stride_bytes, vl);
        vint32m1_t vw = __riscv_vlse32_v_i32m1(base_w, stride_bytes, vl);

        vbool32_t m_valid = __riscv_vmslt_vv_i32m1_b32(vh, vw, vl);

        vint32m1_t vh2 = __riscv_vmul_vv_i32m1(vh, vh, vl);
        vint32m1_t vw2 = __riscv_vmul_vv_i32m1(vw, vw, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vh2, vw2, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vsum, target, vl);
        vbool32_t m_cand = __riscv_vmand_mm_b32(m_valid, m_gt, vl);

        vint64m2_t sum64 = __riscv_vwadd_vx_i64m2(vsum, 0, vl);
        sum64 = __riscv_vsll_vx_i64m2(sum64, 32, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)processed, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint64m2_t idx64 = __riscv_vwadd_vx_i64m2(vidx, 0, vl);

        vint64m2_t vkey = __riscv_vor_vv_i64m2(sum64, idx64, vl);
        vint64m2_t vinf = __riscv_vmv_v_x_i64m2((long long)INF, vl);
        vkey = __riscv_vmerge_vvm_i64m2(vinf, vkey, m_cand, vl);

        vbest = __riscv_vmin_vv_i64m2_tu(vbest, vbest, vkey, vl);
        processed += (int)vl;
    }

    vint64m1_t red = __riscv_vredmin_vs_i64m2_i64m1(vbest, __riscv_vmv_v_x_i64m1((long long)INF, 1), vlmax);
    long long best_key = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    if (best_key != INF) {
        int idx = (int)(best_key & 0xffffffffu);
        ans[0] = pairs[2 * idx];
        ans[1] = pairs[2 * idx + 1];
    }
}

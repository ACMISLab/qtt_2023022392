/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2563
 * Dataset record id: teacher::codenet_5c901bac5cc63a62_variant_a::grounded_direct_v1
 * sample_id: codenet_5c901bac5cc63a62_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int select_hotspot_index(const int *rank_count, const int *penalty, int n, int stride, int min_count)
{
    if (rank_count == 0 || penalty == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int best_idx = -1;
    long best_score = 0;
    int has_candidate = 0;

    for (int i = 0; i < n; ++i) {
        int pos = i * stride;
        int count = *(rank_count + pos);

        if (count < min_count) {
            continue;
        }

        long score = (long)count - (long)*(penalty + pos);
        if ((i & 1) == 0) {
            score += count / 4;
        }

        if (!has_candidate || score > best_score) {
            best_score = score;
            best_idx = i;
            has_candidate = 1;
        }
    }

    return best_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_hotspot_index(const int *rank_count, const int *penalty, int n, int stride, int min_count)
{
    if (rank_count == 0 || penalty == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    const long long long_min = (-9223372036854775807LL - 1);
    const long byte_stride = (long)stride * (long)sizeof(int);

    const unsigned long vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vmax_score = __riscv_vmv_v_x_i64m2(long_min, vlmax);

    for (int i = 0; i < n;) {
        const unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n - i));

        const int *base_rank = rank_count + (long)i * stride;
        const int *base_pen = penalty + (long)i * stride;

        const vint32m1_t v_count = __riscv_vlse32_v_i32m1(base_rank, byte_stride, vl);
        const vint32m1_t v_pen = __riscv_vlse32_v_i32m1(base_pen, byte_stride, vl);

        const vbool32_t m_candidate = __riscv_vmsge_vx_i32m1_b32(v_count, min_count, vl);

        const vint64m2_t v_count64 = __riscv_vsext_vf2_i64m2(v_count, vl);
        const vint64m2_t v_pen64 = __riscv_vsext_vf2_i64m2(v_pen, vl);
        vint64m2_t v_score = __riscv_vsub_vv_i64m2(v_count64, v_pen64, vl);

        const vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (unsigned int)i, vl);
        const vuint32m1_t v_low = __riscv_vand_vx_u32m1(v_idx, 1u, vl);
        const vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(v_low, 0u, vl);

        const vint32m1_t v_div4 = __riscv_vdiv_vx_i32m1(v_count, 4, vl);
        const vint64m2_t v_div4_64 = __riscv_vsext_vf2_i64m2(v_div4, vl);
        v_score = __riscv_vadd_vv_i64m2_tum(m_even, v_score, v_score, v_div4_64, vl);

        vmax_score = __riscv_vmax_vv_i64m2_tum(m_candidate, vmax_score, vmax_score, v_score, vl);

        i += (int)vl;
    }

    const vint64m1_t v_max = __riscv_vredmax_vs_i64m2_i64m1(vmax_score, __riscv_vmv_v_x_i64m1(long_min, 1), vlmax);
    const long long max_score = __riscv_vmv_x_s_i64m1_i64(v_max);

    if (max_score == long_min) {
        return -1;
    }

    for (int i = 0; i < n;) {
        const unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n - i));

        const int *base_rank = rank_count + (long)i * stride;
        const int *base_pen = penalty + (long)i * stride;

        const vint32m1_t v_count = __riscv_vlse32_v_i32m1(base_rank, byte_stride, vl);
        const vint32m1_t v_pen = __riscv_vlse32_v_i32m1(base_pen, byte_stride, vl);

        const vbool32_t m_candidate = __riscv_vmsge_vx_i32m1_b32(v_count, min_count, vl);

        const vint64m2_t v_count64 = __riscv_vsext_vf2_i64m2(v_count, vl);
        const vint64m2_t v_pen64 = __riscv_vsext_vf2_i64m2(v_pen, vl);
        vint64m2_t v_score = __riscv_vsub_vv_i64m2(v_count64, v_pen64, vl);

        const vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (unsigned int)i, vl);
        const vuint32m1_t v_low = __riscv_vand_vx_u32m1(v_idx, 1u, vl);
        const vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(v_low, 0u, vl);

        const vint32m1_t v_div4 = __riscv_vdiv_vx_i32m1(v_count, 4, vl);
        const vint64m2_t v_div4_64 = __riscv_vsext_vf2_i64m2(v_div4, vl);
        v_score = __riscv_vadd_vv_i64m2_tum(m_even, v_score, v_score, v_div4_64, vl);

        const vbool32_t m_eq = __riscv_vmseq_vx_i64m2_b32(v_score, max_score, vl);
        const vbool32_t m_match = __riscv_vmand_mm_b32(m_candidate, m_eq, vl);

        const long first = __riscv_vfirst_m_b32(m_match, vl);
        if (first >= 0) {
            return i + (int)first;
        }

        i += (int)vl;
    }

    return -1;
}

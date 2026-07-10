/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3938
 * Dataset record id: teacher::codenet_968f739289ae90e4_variant_a::grounded_direct_v1
 * sample_id: codenet_968f739289ae90e4_variant_a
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
int score_before_bucket(const int *bucket_len, int bucket_count,
                        const int *values, int value_count,
                        int bucket_idx, int stride, int threshold)
{
    if (bucket_len == 0 || values == 0 || bucket_count <= 0 || value_count <= 0) {
        return 0;
    }

    if (bucket_idx < 1) {
        bucket_idx = 1;
    } else if (bucket_idx > bucket_count) {
        bucket_idx = bucket_count;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int stop = 0;
    for (int i = 0; i < bucket_idx; ++i) {
        int len = bucket_len[i];
        if (len > 0) {
            stop += len;
        }
    }

    if (stop > value_count) {
        stop = value_count;
    }

    int score = 0;
    for (int i = 0; i < stop; i += stride) {
        int v = *(values + i);
        if (v >= threshold) {
            score += v;
        } else if (((i / stride) & 1) == 0) {
            score -= (threshold - v);
        } else {
            score += v - threshold / 2;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_before_bucket(const int *bucket_len, int bucket_count, const int *values, int value_count, int bucket_idx, int stride, int threshold)
{
    if (bucket_len == 0 || values == 0 || bucket_count <= 0 || value_count <= 0) {
        return 0;
    }

    if (bucket_idx < 1) {
        bucket_idx = 1;
    } else if (bucket_idx > bucket_count) {
        bucket_idx = bucket_count;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int stop = 0;
    for (int i = 0; i < bucket_idx; ++i) {
        int len = bucket_len[i];
        if (len > 0) {
            stop += len;
        }
    }

    if (stop > value_count) {
        stop = value_count;
    }

    int half_threshold = threshold / 2;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    unsigned int step = 0U;
    while (i < stop) {
        int rem_steps = 1 + (stop - 1 - i) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem_steps);

        vint32m1_t vval = __riscv_vlse32_v_i32m1((const int32_t *)(values + i), byte_stride, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vval, threshold, vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vidx, step, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vstep, 1U, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0U, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0U, vl);

        vbool32_t m_lt_even = __riscv_vmand_mm_b32(m_lt, m_even, vl);
        vbool32_t m_lt_odd = __riscv_vmand_mm_b32(m_lt, m_odd, vl);

        vint32m1_t vpen = __riscv_vmv_v_x_i32m1(0, vl);
        vpen = __riscv_vmerge_vxm_i32m1(vpen, threshold, m_lt_even, vl);
        vpen = __riscv_vmerge_vxm_i32m1(vpen, half_threshold, m_lt_odd, vl);

        vint32m1_t vterm = __riscv_vsub_vv_i32m1(vval, vpen, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);

        i += (int)((size_t)stride * vl);
        step += (unsigned int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t score = 0;
    __riscv_vse32_v_i32m1(&score, vsum, 1);
    return (int)score;
}

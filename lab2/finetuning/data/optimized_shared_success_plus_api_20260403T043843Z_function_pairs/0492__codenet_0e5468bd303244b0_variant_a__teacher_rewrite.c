/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0492
 * Dataset record id: teacher::codenet_0e5468bd303244b0_variant_a::grounded_direct_v1
 * sample_id: codenet_0e5468bd303244b0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int stride_group_score(const int *values, int n, int stride, int *leader, int *group_size) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    for (int i = 0; i < n; ++i) {
        leader[i] = i;
        group_size[i] = 1;
    }

    for (int i = stride; i < n; i += stride) {
        int cur = values[i];
        int prev = values[i - stride];
        if (cur <= prev) {
            int root = leader[i - stride];
            leader[i] = root;
            group_size[root] += 1;
            score += (prev - cur);
        } else {
            score += (cur - prev);
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_group_score(const int *values, int n, int stride, int *leader, int *group_size)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(leader + i), v_idx, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(group_size + i), __riscv_vmv_v_x_u32m1(1, vl), vl);
        i += (int)vl;
    }

    int count = (n - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    long long score = 0;
    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *prev_base = values + (ptrdiff_t)k * stride;
        const int *cur_base = prev_base + stride;

        vint32m1_t v_prev = __riscv_vlse32_v_i32m1(prev_base, byte_stride, vl);
        vint32m1_t v_cur = __riscv_vlse32_v_i32m1(cur_base, byte_stride, vl);
        vint32m1_t diff = __riscv_vsub_vv_i32m1(v_cur, v_prev, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vint32m1_t absdiff = __riscv_vmerge_vvm_i32m1(diff, __riscv_vneg_v_i32m1(diff, vl), m_neg, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(absdiff, __riscv_vmv_v_x_i32m1(0, vl), vl);
        score += (long long)__riscv_vmv_x_s_i32m1_i32(red);

        k += (int)vl;
    }

    for (int i = stride; i < n; i += stride) {
        int cur = values[i];
        int prev = values[i - stride];
        if (cur <= prev) {
            int root = leader[i - stride];
            leader[i] = root;
            group_size[root] += 1;
        }
    }

    return (int)score;
}

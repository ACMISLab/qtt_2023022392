/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3452
 * Dataset record id: teacher::codenet_82eca81a24fd495c_variant_a::grounded_direct_v1
 * sample_id: codenet_82eca81a24fd495c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long refresh_heap_max_and_fold(int *nodes, int n, int leaf_idx, int new_value, int stride, int penalty) {
    if (nodes == 0 || n <= 0 || leaf_idx < 0 || leaf_idx >= n) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    nodes[leaf_idx] = new_value;

    int idx = leaf_idx;
    while (idx > 0) {
        int parent = (idx - 1) / 2;
        int left = parent * 2 + 1;
        int right = left + 1;

        int merged = nodes[left];
        if (right < n && nodes[right] > merged) {
            merged = nodes[right];
        }

        if (nodes[parent] == merged) {
            break;
        }

        nodes[parent] = merged;
        idx = parent;
    }

    long long acc = 0;
    for (int i = 0; i < n; i += stride) {
        int v = *(nodes + i);
        if ((i & 1) == 0) {
            if (v > penalty) {
                acc += (long long)(v - penalty);
            } else {
                acc += v;
            }
        } else {
            if (v < -penalty) {
                acc -= (long long)(-penalty - v);
            } else {
                acc -= v;
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long refresh_heap_max_and_fold(int *nodes, int n, int leaf_idx, int new_value, int stride, int penalty)
{
    if (nodes == 0 || n <= 0 || leaf_idx < 0 || leaf_idx >= n) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    nodes[leaf_idx] = new_value;

    int idx = leaf_idx;
    while (idx > 0) {
        int parent = (idx - 1) / 2;
        int left = parent * 2 + 1;
        int right = left + 1;

        int merged = nodes[left];
        if (right < n && nodes[right] > merged) {
            merged = nodes[right];
        }

        if (nodes[parent] == merged) {
            break;
        }

        nodes[parent] = merged;
        idx = parent;
    }

    long long acc = 0;
    const int elem_count = (n + stride - 1) / stride;
    if (elem_count <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)elem_count);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    const int neg_penalty = (penalty == (-2147483647 - 1)) ? penalty : -penalty;
    const int stride_is_odd = (stride & 1);
    const vuint32m1_t lane_parity = stride_is_odd ? __riscv_vand_vx_u32m1(vid, 1u, vlmax) : vid;

    for (int k = 0; k < elem_count; k += (int)vlmax) {
        const size_t remaining = (size_t)(elem_count - k);
        const vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
        const int32_t *base = (const int32_t *)(nodes + (ptrdiff_t)k * (ptrdiff_t)stride);

        const vint32m1_t v = __riscv_vlse32_v_i32m1_m(active, base, byte_stride, vlmax);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, penalty, vlmax);
        const vint32m1_t v_minus_pen = __riscv_vsub_vx_i32m1(v, penalty, vlmax);
        const vint32m1_t contrib_even = __riscv_vmerge_vvm_i32m1(v, v_minus_pen, m_gt, vlmax);

        const vint32m1_t v_neg = __riscv_vneg_v_i32m1(v, vlmax);
        const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, neg_penalty, vlmax);
        const vint32m1_t v_plus_pen = __riscv_vadd_vx_i32m1(v, penalty, vlmax);
        const vint32m1_t contrib_odd = __riscv_vmerge_vvm_i32m1(v_neg, v_plus_pen, m_lt, vlmax);

        vint32m1_t contrib = contrib_even;
        if (stride_is_odd) {
            const uint32_t base_parity = (uint32_t)(k & 1);
            const vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(lane_parity, base_parity, vlmax);
            contrib = __riscv_vmerge_vvm_i32m1(contrib_odd, contrib_even, m_even, vlmax);
        }

        const vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vlmax);
        vacc = __riscv_vadd_vv_i64m2_m(active, vacc, contrib64, vlmax);
    }

    acc = (long long)__riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
    return acc;
}

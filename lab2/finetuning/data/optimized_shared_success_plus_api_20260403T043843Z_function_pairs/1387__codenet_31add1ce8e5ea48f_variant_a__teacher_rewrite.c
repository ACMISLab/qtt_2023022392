/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1387
 * Dataset record id: teacher::codenet_31add1ce8e5ea48f_variant_a::grounded_direct_v1
 * sample_id: codenet_31add1ce8e5ea48f_variant_a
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
int merge_path_signal_score(int a, int b, const int *jump, const int *signal, int node_count, int levels, int stride) {
    if (!jump || node_count <= 0 || levels <= 0 || stride < levels) {
        return -1;
    }
    if (a < 0 || a >= node_count || b < 0 || b >= node_count) {
        return -1;
    }

    if (a == b) {
        return signal ? signal[a] : a;
    }

    int score = 0;

    for (int k = levels - 1; k >= 0; --k) {
        int pa = jump[a * stride + k];
        int pb = jump[b * stride + k];

        if (pa == pb) {
            continue;
        }
        if (pa < 0 || pa >= node_count || pb < 0 || pb >= node_count) {
            continue;
        }

        int va = signal ? signal[a] : a;
        int vb = signal ? signal[b] : b;
        int diff = va - vb;
        if (diff < 0) {
            diff = -diff;
        }
        score += diff;

        a = pa;
        b = pb;
    }

    int guard = node_count;
    while (a != b && guard > 0) {
        int na = jump[a * stride];
        int nb = jump[b * stride];

        if (na < 0 || na >= node_count || nb < 0 || nb >= node_count) {
            return -1;
        }

        int va = signal ? signal[a] : a;
        int vb = signal ? signal[b] : b;
        int diff = va - vb;
        if (diff < 0) {
            diff = -diff;
        }
        score += diff;

        a = na;
        b = nb;
        --guard;
    }

    if (a != b) {
        return -1;
    }

    score += signal ? signal[a] : a;
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_path_signal_score(int a, int b, const int *jump, const int *signal, int node_count, int levels, int stride)
{
    if (!jump || node_count <= 0 || levels <= 0 || stride < levels) {
        return -1;
    }
    if (a < 0 || a >= node_count || b < 0 || b >= node_count) {
        return -1;
    }
    if (a == b) {
        return signal ? signal[a] : a;
    }

    int score = 0;

    for (int k = levels - 1; k >= 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k + 1));
        int base_index_a = a * stride + k;
        int base_index_b = b * stride + k;

        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int32_t);
        vint32m1_t vpa = __riscv_vlse32_v_i32m1((const int32_t *)(jump + base_index_a), neg_stride, vl);
        vint32m1_t vpb = __riscv_vlse32_v_i32m1((const int32_t *)(jump + base_index_b), neg_stride, vl);

        vbool32_t mdiff = __riscv_vmsne_vv_i32m1_b32(vpa, vpb, vl);
        vbool32_t ma = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(vpa, 0, vl),
                                            __riscv_vmslt_vx_i32m1_b32(vpa, node_count, vl), vl);
        vbool32_t mb = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(vpb, 0, vl),
                                            __riscv_vmslt_vx_i32m1_b32(vpb, node_count, vl), vl);
        vbool32_t m = __riscv_vmand_mm_b32(mdiff, __riscv_vmand_mm_b32(ma, mb, vl), vl);

        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            vint32m1_t vpa_sd = __riscv_vslidedown_vx_i32m1(vpa, (size_t)first, vl);
            vint32m1_t vpb_sd = __riscv_vslidedown_vx_i32m1(vpb, (size_t)first, vl);
            int pa = (int)__riscv_vmv_x_s_i32m1_i32(vpa_sd);
            int pb = (int)__riscv_vmv_x_s_i32m1_i32(vpb_sd);

            int va = signal ? signal[a] : a;
            int vb = signal ? signal[b] : b;
            int diff = va - vb;
            if (diff < 0) {
                diff = -diff;
            }
            score += diff;

            a = pa;
            b = pb;

            k -= (int)first + 1;
        } else {
            k -= (int)vl;
        }
    }

    int guard = node_count;
    while (a != b && guard > 0) {
        int na = jump[a * stride];
        int nb = jump[b * stride];

        if (na < 0 || na >= node_count || nb < 0 || nb >= node_count) {
            return -1;
        }

        int va = signal ? signal[a] : a;
        int vb = signal ? signal[b] : b;
        int diff = va - vb;
        if (diff < 0) {
            diff = -diff;
        }
        score += diff;

        a = na;
        b = nb;
        --guard;
    }

    if (a != b) {
        return -1;
    }

    score += signal ? signal[a] : a;
    return score;
}

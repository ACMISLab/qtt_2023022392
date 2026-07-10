/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0423
 * Dataset record id: teacher::codenet_09b038667944c6e6_variant_a::grounded_direct_v1
 * sample_id: codenet_09b038667944c6e6_variant_a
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
int prune_stride_candidates(const int *values, int n, int stride, int limit,
                            int *active, int *anchors, int anchors_cap,
                            long long *removed_sum) {
    if (removed_sum) {
        *removed_sum = 0;
    }
    if (values == 0 || active == 0 || n <= 0) {
        return -1;
    }
    if (anchors_cap > 0 && anchors == 0) {
        return -1;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (anchors_cap < 0) {
        anchors_cap = 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }

    int anchor_count = 0;
    long long penalty = 0;

    for (int i = 0; i < n; i += stride) {
        if (active[i]) {
            if (anchor_count < anchors_cap) {
                anchors[anchor_count] = i;
            }
            anchor_count++;
        }

        int usable = anchor_count < anchors_cap ? anchor_count : anchors_cap;
        for (int j = 0; j < usable; ++j) {
            int idx = i + anchors[j];
            if (idx >= n) {
                break;
            }

            if (active[idx]) {
                int delta = values[idx] - values[i];
                if (delta > limit) {
                    active[idx] = 0;
                    penalty += (long long)delta;
                }
                if (values[i] != 0 && (values[idx] % values[i]) == 0) {
                    break;
                }
            }
        }
    }

    if (removed_sum) {
        *removed_sum = penalty;
    }
    return anchor_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_stride_candidates(const int *values,
                           int n,
                           int stride,
                           int limit,
                           int *active,
                           int *anchors,
                           int anchors_cap,
                           long long *removed_sum)
{
    if (removed_sum) {
        *removed_sum = 0;
    }
    if (values == 0 || active == 0 || n <= 0) {
        return -1;
    }
    if (anchors_cap > 0 && anchors == 0) {
        return -1;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (anchors_cap < 0) {
        anchors_cap = 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(active + i, ones, vl);
        i += (int)vl;
    }

    int anchor_count = 0;
    long long penalty = 0;

    for (int i = 0; i < n; i += stride) {
        if (active[i]) {
            if (anchor_count < anchors_cap) {
                anchors[anchor_count] = i;
            }
            anchor_count++;
        }

        int usable = anchor_count < anchors_cap ? anchor_count : anchors_cap;
        int vi = values[i];

        int j = 0;
        while (j < usable) {
            size_t vl_chunk = __riscv_vsetvl_e32m1((size_t)(usable - j));

            vint32m1_t va = __riscv_vle32_v_i32m1(anchors + j, vl_chunk);
            vint32m1_t vidx = __riscv_vadd_vx_i32m1(va, i, vl_chunk);

            vbool32_t m_out = __riscv_vmsge_vx_i32m1_b32(vidx, n, vl_chunk);
            long pos_out = __riscv_vfirst_m_b32(m_out, vl_chunk);

            size_t vl = vl_chunk;
            int break_inner = 0;
            if (pos_out >= 0) {
                vl = (size_t)pos_out;
                break_inner = 1;
            }
            if (vl == 0) {
                break;
            }

            vuint32m1_t idx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
            vuint32m1_t off = __riscv_vsll_vx_u32m1(idx_u, 2, vl);

            vint32m1_t vact = __riscv_vluxei32_v_i32m1((const int32_t *)active, off, vl);
            vint32m1_t vval = __riscv_vluxei32_v_i32m1((const int32_t *)values, off, vl);

            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);

            if (!break_inner && vi != 0) {
                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vval, vi, vl);
                vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_break = __riscv_vmand_mm_b32(m_active, m_rem0, vl);

                long pos_break = __riscv_vfirst_m_b32(m_break, vl);
                if (pos_break >= 0) {
                    vl = (size_t)pos_break + 1;
                    break_inner = 1;
                }
            }

            vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vval, vi, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdelta, limit, vl);

            vbool32_t m_pen = __riscv_vmand_mm_b32(m_active, m_gt, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vdiff_act = __riscv_vsub_vv_i32m1(vzero, vact, vl);
            vint32m1_t vact_new = __riscv_vadd_vv_i32m1_m(m_gt, vact, vdiff_act, vl);
            __riscv_vsuxei32_v_i32m1((int32_t *)active, off, vact_new, vl);

            if (__riscv_vcpop_m_b32(m_pen, vl) != 0) {
                vint32m1_t vdelta_masked = __riscv_vadd_vv_i32m1_m(m_pen, vzero, vdelta, vl);
                vint64m2_t vdelta64 = __riscv_vwadd_vx_i64m2(vdelta_masked, 0, vl);
                vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vdelta64, z64, vl);
                int64_t part = 0;
                __riscv_vse64_v_i64m1(&part, red, (size_t)1);
                penalty += (long long)part;
            }

            if (break_inner) {
                break;
            }

            j += (int)vl;
        }
    }

    if (removed_sum) {
        *removed_sum = penalty;
    }
    return anchor_count;
}

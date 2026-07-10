/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4289
 * Dataset record id: teacher::codenet_a4a9c161b7eab7dd_variant_a::grounded_direct_v1
 * sample_id: codenet_a4a9c161b7eab7dd_variant_a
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
long long update_tree_and_reduce(
    long long *tree,
    int size,
    const int *idx_list,
    const long long *delta_list,
    int update_count,
    int stride,
    long long cap)
{
    if (size <= 0 || tree == 0 || idx_list == 0 || delta_list == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    for (int u = 0; u < update_count; ++u) {
        int idx = idx_list[u];
        long long x = delta_list[u];

        if (idx <= 0 || idx > size || x == 0) {
            continue;
        }

        while (idx <= size) {
            long long *cell = tree + idx;
            long long next = *cell + x;

            if (cap > 0 && next > cap) {
                *cell = cap;
            } else if (cap > 0 && next < -cap) {
                *cell = -cap;
            } else {
                *cell = next;
            }

            if ((idx & 1) == 0) {
                x -= x / 4;
            } else {
                x -= x / 3;
            }
            if (x == 0) {
                break;
            }

            idx += (idx & -idx);
        }
    }

    long long acc = 0;
    int i = 1;
    while (i <= size) {
        long long v = tree[i];
        if ((i % 2) == 0) {
            acc += v;
        } else if (v > 0) {
            acc += v / 2;
        } else {
            acc -= v;
        }
        i += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long update_tree_and_reduce(long long *tree, int size, const int *idx_list, const long long *delta_list, int update_count, int stride, long long cap)
{
    if (size <= 0 || tree == 0 || idx_list == 0 || delta_list == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    for (int u = 0; u < update_count; ++u) {
        int idx = idx_list[u];
        long long x = delta_list[u];

        if (idx <= 0 || idx > size || x == 0) {
            continue;
        }

        while (idx <= size) {
            long long *cell = tree + idx;
            long long next = *cell + x;

            if (cap > 0 && next > cap) {
                *cell = cap;
            } else if (cap > 0 && next < -cap) {
                *cell = -cap;
            } else {
                *cell = next;
            }

            if ((idx & 1) == 0) {
                x -= x / 4;
            } else {
                x -= x / 3;
            }
            if (x == 0) {
                break;
            }

            idx += (idx & -idx);
        }
    }

    const int stride_step = stride;
    int i = 1;
    size_t remaining = (size_t)(((size - 1) / stride_step) + 1);
    ptrdiff_t byte_stride = (ptrdiff_t)stride_step * (ptrdiff_t)sizeof(long long);

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    const int64_t *p = (const int64_t *)(tree + 1);
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e64m1(remaining);
        vint64m1_t vv = __riscv_vlse64_v_i64m1(p, byte_stride, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vbool64_t meven;
        if ((stride_step & 1) == 0) {
            meven = ((i & 1) == 0) ? __riscv_vmseq_vv_u64m1_b64(vid, vid, vl)
                                   : __riscv_vmseq_vx_u64m1_b64(vid, (uint64_t)-1, vl);
        } else {
            vuint64m1_t vid_lsb = __riscv_vand_vx_u64m1(vid, 1, vl);
            vbool64_t meven_lanes = __riscv_vmseq_vx_u64m1_b64(vid_lsb, 0, vl);
            vbool64_t modd_lanes = __riscv_vmnot_m_b64(meven_lanes, vl);
            meven = ((i & 1) == 0) ? meven_lanes : modd_lanes;
        }

        vbool64_t modd = __riscv_vmnot_m_b64(meven, vl);
        vbool64_t mpos = __riscv_vmsgt_vx_i64m1_b64(vv, 0, vl);
        vint64m1_t vhalf = __riscv_vsra_vx_i64m1(vv, 1, vl);
        vint64m1_t vneg = __riscv_vneg_v_i64m1(vv, vl);
        vint64m1_t vodd = __riscv_vmerge_vvm_i64m1(vneg, vhalf, mpos, vl);
        vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(vv, vodd, modd, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);

        i += (int)vl * stride_step;
        p = (const int64_t *)((const char *)p + (ptrdiff_t)vl * byte_stride);
        remaining -= vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(vred);
}

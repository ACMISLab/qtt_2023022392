/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4854
 * Dataset record id: teacher::codenet_be182c4e2b2fc982_variant_a::grounded_direct_v1
 * sample_id: codenet_be182c4e2b2fc982_variant_a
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
int stride_reverse_conditional_reduce(const int *src, int n, int stride, int stop_value, int adjust, int *workspace, int workspace_cap, int *out_count) {
    int idx = 0;
    int top = 0;
    int write = 0;
    int acc = 0;

    if (out_count) {
        *out_count = 0;
    }
    if (!src || !workspace || n <= 0 || stride <= 0 || workspace_cap <= 0) {
        return 0;
    }

    while (idx < n && top < workspace_cap) {
        int v = *(src + idx);
        if (v == stop_value) {
            break;
        }
        *(workspace + top) = v;
        top++;
        idx += stride;
    }

    while (top > 0) {
        int v = *(workspace + (top - 1));
        top--;

        if ((v & 1) == 0) {
            v += adjust;
        } else {
            v -= adjust;
        }

        *(workspace + write) = v;
        acc += v;

        if (v >= 0) {
            acc += write;
        } else {
            acc -= write;
        }

        write++;
    }

    if (out_count) {
        *out_count = write;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_reverse_conditional_reduce(const int *src, int n, int stride, int stop_value, int adjust, int *workspace, int workspace_cap, int *out_count)
{
    int idx = 0;
    int top = 0;
    int acc = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;
    const int32_t idx_base[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const int32_t two_adjust = (int32_t)((int64_t)adjust * 2);

    if (out_count) {
        *out_count = 0;
    }
    if (!src || !workspace || n <= 0 || stride <= 0 || workspace_cap <= 0) {
        return 0;
    }

    while (idx < n && top < workspace_cap) {
        int v = *(src + idx);
        if (v == stop_value) {
            break;
        }
        *(workspace + top) = v;
        top++;
        idx += stride;
    }

    const int total = top;
    const int half = (total + 1) / 2;

    int out_pos = 0;
    int src_pos = total - 1;
    while (out_pos < half) {
        int remaining = half - out_pos;
        int avl = remaining < 16 ? remaining : 16;
        size_t vl = __riscv_vsetvl_e32m1((size_t)avl);

        vint32m1_t vw = __riscv_vlse32_v_i32m1(workspace + src_pos, -(long)sizeof(int), vl);
        vint32m1_t vout = __riscv_vsub_vx_i32m1(vw, adjust, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vw, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        vout = __riscv_vadd_vx_i32m1_m(meven, vout, two_adjust, vl);

        __riscv_vse32_v_i32m1(workspace + out_pos, vout, vl);

        vint32m1_t vidx = __riscv_vle32_v_i32m1(idx_base, vl);
        vint32m1_t vwrite = __riscv_vadd_vx_i32m1(vidx, out_pos, vl);
        vint32m1_t contrib = __riscv_vadd_vv_i32m1(vout, vwrite, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vout, 0, vl);
        vint32m1_t vwrite2 = __riscv_vadd_vv_i32m1(vwrite, vwrite, vl);
        contrib = __riscv_vsub_vv_i32m1_m(mneg, contrib, vwrite2, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

        out_pos += (int)vl;
        src_pos -= (int)vl;
    }

    int pos = half;
    while (pos < total) {
        int remaining = total - pos;
        int avl = remaining < 16 ? remaining : 16;
        size_t vl = __riscv_vsetvl_e32m1((size_t)avl);

        vint32m1_t vw = __riscv_vle32_v_i32m1(workspace + pos, vl);
        vint32m1_t vtmp = __riscv_vsub_vx_i32m1(vw, adjust, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vw, 1, vl);
        vbool32_t meven0 = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        vtmp = __riscv_vadd_vx_i32m1_m(meven0, vtmp, two_adjust, vl);

        vint32m1_t vout = __riscv_vsub_vx_i32m1(vtmp, adjust, vl);
        vint32m1_t vlsb2 = __riscv_vand_vx_i32m1(vtmp, 1, vl);
        vbool32_t meven1 = __riscv_vmseq_vx_i32m1_b32(vlsb2, 0, vl);
        vout = __riscv_vadd_vx_i32m1_m(meven1, vout, two_adjust, vl);

        __riscv_vse32_v_i32m1(workspace + pos, vout, vl);

        vint32m1_t vidx = __riscv_vle32_v_i32m1(idx_base, vl);
        vint32m1_t vwrite = __riscv_vadd_vx_i32m1(vidx, pos, vl);
        vint32m1_t contrib = __riscv_vadd_vv_i32m1(vout, vwrite, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vout, 0, vl);
        vint32m1_t vwrite2 = __riscv_vadd_vv_i32m1(vwrite, vwrite, vl);
        contrib = __riscv_vsub_vv_i32m1_m(mneg, contrib, vwrite2, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

        pos += (int)vl;
    }

    if (out_count) {
        *out_count = total;
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    acc = (int)__riscv_vmv_x_s_i32m1_i32(vres);
    return acc;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6026
 * Dataset record id: teacher::codenet_322757f9d5c48046_variant_a::whitelist_strict_v1
 * sample_id: codenet_322757f9d5c48046_variant_a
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
int build_strided_conditional_tree(const int *src, int n, int stride, int *tree, int *level_stat) {
    if (src == 0 || tree == 0 || level_stat == 0 || n <= 0 || stride <= 0) return 0;

    int k = 1;
    while (k < n) k <<= 1;

    int i = 0;
    while (i < 2 * k) {
        tree[i] = 0;
        i++;
    }

    int prev = 0;
    i = 0;
    while (i < n) {
        int v = src[i * stride];
        if (v < 0) v = 0;
        if (i > 0 && v < prev) v += (prev - v) / 2;
        tree[k + i] = v;
        prev = v;
        i++;
    }

    while (i < k) {
        tree[k + i] = prev;
        i++;
    }

    int width = k;
    int level = 0;
    while (width > 1) {
        int child_base = width;
        int j = 0;
        int rise_count = 0;
        while (j < width) {
            int a = tree[child_base + j];
            int b = tree[child_base + j + 1];
            int parent;
            if (a >= b) {
                parent = a - (a - b) / 3;
            } else {
                parent = b - (b - a) / 3;
                rise_count++;
            }
            tree[(child_base + j) >> 1] = parent;
            j += 2;
        }
        level_stat[level] = rise_count;
        level++;
        width >>= 1;
    }

    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_conditional_tree(const int *src, int n, int stride, int *tree, int *level_stat)
{
    if (src == 0 || tree == 0 || level_stat == 0 || n <= 0 || stride <= 0) return 0;

    int k = 1;
    while (k < n) k <<= 1;

    int total = 2 * k;
    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(tree + idx), vz, vl);
        idx += (int)vl;
    }

    int prev = 0;
    int i = 0;
    for (; i < n; ++i) {
        int v = src[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v < 0) v = 0;
        if (i > 0 && v < prev) v += (prev - v) / 2;
        tree[k + i] = v;
        prev = v;
    }

    int remain = k - i;
    for (int off = 0; off < remain; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(remain - off));
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)prev, vl);
        __riscv_vse32_v_i32m1((int32_t *)(tree + k + i + off), vfill, vl);
        off += (int)vl;
    }

    int width = k;
    int level = 0;
    while (width > 1) {
        int child_base = width;
        int parent_base = child_base >> 1;
        int parents = width >> 1;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)parents);
        vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0u, vlmax);

        ptrdiff_t byte_stride2 = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);
        for (int p = 0; p < parents; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(parents - p));

            const int32_t *base_a = (const int32_t *)(tree + child_base + (p << 1));
            const int32_t *base_b = (const int32_t *)(tree + child_base + (p << 1) + 1);

            vint32m1_t va = __riscv_vlse32_v_i32m1(base_a, byte_stride2, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(base_b, byte_stride2, vl);

            vbool32_t m_rise = __riscv_vmslt_vv_i32m1_b32(va, vb, vl);
            vcnt = __riscv_vadd_vx_u32m1_m(m_rise, vcnt, 1u, vl);

            vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vb, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vmax, vmin, vl);
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vdiff, 3, vl);
            vint32m1_t vparent = __riscv_vsub_vv_i32m1(vmax, vdiv, vl);

            __riscv_vse32_v_i32m1((int32_t *)(tree + parent_base + p), vparent, vl);

            p += (int)vl;
        }

        const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
        const vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vlmax);
        level_stat[level] = (int)__riscv_vmv_x_s_u32m1_u32(vsum);
        level++;
        width >>= 1;
    }

    return k;
}

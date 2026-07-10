/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3856
 * Dataset record id: teacher::codenet_939bc4680b1e132f_variant_a::grounded_direct_v1
 * sample_id: codenet_939bc4680b1e132f_variant_a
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
void rebuild_segment_window_strided(int *tree, const int *src, int leaf_count, int start, int count, int stride, int gate)
{
    if (tree == 0 || src == 0 || leaf_count <= 1 || count <= 0 || stride <= 0) {
        return;
    }

    if (gate < 0) {
        gate = 0;
    }

    if (start < 0) {
        start = 0;
    }
    if (start >= leaf_count) {
        return;
    }
    if (count > leaf_count - start) {
        count = leaf_count - start;
    }

    int *leaf = tree + leaf_count + start;

    for (int i = 0; i < count; ++i) {
        int incoming = src[i * stride];
        int current = leaf[i];
        int delta = incoming - current;
        int abs_delta = (delta < 0) ? -delta : delta;

        if (abs_delta >= gate) {
            leaf[i] = incoming;
        } else {
            leaf[i] = current + delta / 2;
        }
    }

    int left = (leaf_count + start) >> 1;
    int right = (leaf_count + start + count - 1) >> 1;

    while (left > 0) {
        for (int k = left; k <= right; ++k) {
            int a = tree[k << 1];
            int b = tree[(k << 1) + 1];
            int sum = a + b;
            tree[k] = (sum > gate) ? sum : ((a > b) ? a : b);
        }
        left >>= 1;
        right >>= 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rebuild_segment_window_strided(int *tree, const int *src, int leaf_count, int start, int count, int stride, int gate)
{
    if (tree == 0 || src == 0 || leaf_count <= 1 || count <= 0 || stride <= 0) {
        return;
    }

    if (gate < 0) {
        gate = 0;
    }

    if (start < 0) {
        start = 0;
    }
    if (start >= leaf_count) {
        return;
    }
    if (count > leaf_count - start) {
        count = leaf_count - start;
    }

    int *leaf = tree + leaf_count + start;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const vint32m1_t vin = __riscv_vlse32_v_i32m1(src + i * stride, byte_stride, vl);
        const vint32m1_t vcur = __riscv_vle32_v_i32m1(leaf + i, vl);
        const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vin, vcur, vl);

        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
        const vint32m1_t vneg = __riscv_vmul_vx_i32m1(vdelta, -1, vl);
        const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdelta, vneg, mneg, vl);

        const vbool32_t mltgate = __riscv_vmslt_vx_i32m1_b32(vabs, gate, vl);
        const vbool32_t mgegate = __riscv_vmnot_m_b32(mltgate, vl);

        const vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vdelta, 2, vl);
        const vint32m1_t vnew = __riscv_vadd_vv_i32m1(vcur, vhalf, vl);
        const vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vnew, vin, mgegate, vl);

        __riscv_vse32_v_i32m1(leaf + i, vout, vl);
        i += (int)vl;
    }

    int left = (leaf_count + start) >> 1;
    int right = (leaf_count + start + count - 1) >> 1;

    while (left > 0) {
        ptrdiff_t pair_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
        for (int k = left; k <= right; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(right - k + 1));

            const vint32m1_t va = __riscv_vlse32_v_i32m1(tree + (k << 1), pair_stride, vl);
            const vint32m1_t vb = __riscv_vlse32_v_i32m1(tree + (k << 1) + 1, pair_stride, vl);

            const vint32m1_t vsum = __riscv_vadd_vv_i32m1(va, vb, vl);

            const vbool32_t maltb = __riscv_vmslt_vv_i32m1_b32(va, vb, vl);
            const vint32m1_t vmax = __riscv_vmerge_vvm_i32m1(va, vb, maltb, vl);

            const vint32m1_t vgate = __riscv_vmv_v_x_i32m1(gate, vl);
            const vbool32_t mglt = __riscv_vmslt_vv_i32m1_b32(vgate, vsum, vl);
            const vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vmax, vsum, mglt, vl);

            __riscv_vse32_v_i32m1(tree + k, vout, vl);
            k += (int)vl;
        }
        left >>= 1;
        right >>= 1;
    }
}

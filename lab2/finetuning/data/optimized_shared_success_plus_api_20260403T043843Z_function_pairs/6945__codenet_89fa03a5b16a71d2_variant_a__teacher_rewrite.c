/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6945
 * Dataset record id: teacher::codenet_89fa03a5b16a71d2_variant_a::grounded_direct_v1
 * sample_id: codenet_89fa03a5b16a71d2_variant_a
 * split: val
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
int build_strided_conditional_tree(const int *input, int n, int base, int *tree, int stride, int limit) {
    if (input == 0 || tree == 0 || n <= 0 || base <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int len = (n < base) ? n : base;

    for (int i = 0; i < base; ++i) {
        tree[base + i] = (i < len) ? input[i] : 0;
    }

    for (int i = base - 1; i > 0; --i) {
        int left = tree[i << 1];
        int right = tree[(i << 1) | 1];
        int merged = left + right;
        if (merged > limit) {
            merged = limit + (merged - limit) / 2;
        } else if (merged < -limit) {
            merged = -limit + (merged + limit) / 2;
        }
        tree[i] = merged;
    }

    int reduction = 0;
    for (int i = 0; i < len; i += stride) {
        int v = *(input + i);
        reduction += v;
        if (v > 0 && (i & 1) == 0) {
            int leaf = base + i;
            tree[leaf] = tree[leaf] + reduction;
        }
    }

    for (int i = base - 1; i > 0; --i) {
        tree[i] = tree[i << 1] + tree[(i << 1) | 1];
    }

    return tree[1] + reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_conditional_tree(const int *input, int n, int base, int *tree, int stride, int limit) {
    if (input == 0 || tree == 0 || n <= 0 || base <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int len = (n < base) ? n : base;

    int *leaf = tree + base;
    {
        const int32_t *src = (const int32_t *)input;
        int32_t *dst = (int32_t *)leaf;
        int remaining = len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
            __riscv_vse32_v_i32m8(dst, v, vl);
            src += vl;
            dst += vl;
            remaining -= (int)vl;
        }
    }
    {
        int remaining = base - len;
        int32_t *dst = (int32_t *)(leaf + len);
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t z = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(dst, z, vl);
            dst += vl;
            remaining -= (int)vl;
        }
    }

    for (int i = base - 1; i > 0; --i) {
        int left = tree[i << 1];
        int right = tree[(i << 1) | 1];
        int merged = left + right;
        if (merged > limit) {
            merged = limit + (merged - limit) / 2;
        } else if (merged < -limit) {
            merged = -limit + (merged + limit) / 2;
        }
        tree[i] = merged;
    }

    int reduction = 0;
    for (int i = 0; i < len; i += stride) {
        int v = *(input + i);
        reduction += v;
        if (v > 0 && (i & 1) == 0) {
            int leaf_i = base + i;
            tree[leaf_i] = tree[leaf_i] + reduction;
        }
    }

    for (int i = base - 1; i > 0; --i) {
        tree[i] = tree[i << 1] + tree[(i << 1) | 1];
    }

    return tree[1] + reduction;
}

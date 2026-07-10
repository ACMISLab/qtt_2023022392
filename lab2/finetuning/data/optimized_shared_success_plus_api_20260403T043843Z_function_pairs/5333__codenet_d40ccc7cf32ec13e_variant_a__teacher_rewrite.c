/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5333
 * Dataset record id: teacher::codenet_d40ccc7cf32ec13e_variant_a::grounded_direct_v1
 * sample_id: codenet_d40ccc7cf32ec13e_variant_a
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
int build_strided_max_tree(const int *src, int n, int *tree, int tree_len, int pad_value) {
    if (src == 0 || tree == 0 || n <= 0 || tree_len <= 0) {
        return pad_value;
    }

    int leaves = 1;
    while (leaves < n && leaves < 1073741824) {
        leaves <<= 1;
    }
    if (leaves < n) {
        return pad_value;
    }

    int needed = leaves * 2 - 1;
    int limit = needed < tree_len ? needed : tree_len;

    int i = 0;
    while (i < limit) {
        tree[i] = pad_value;
        i++;
    }

    int leaf_base = leaves - 1;
    i = 0;
    while (i < n) {
        long long pos = (long long)leaf_base + (long long)i;
        if (pos >= tree_len) {
            break;
        }
        int v = src[i];
        if (v > tree[(int)pos]) {
            tree[(int)pos] = v;
        }
        i++;
    }

    int node = leaf_base - 1;
    while (node >= 0) {
        int left = node * 2 + 1;
        int right = left + 1;
        int lval = left < tree_len ? tree[left] : pad_value;
        int rval = right < tree_len ? tree[right] : pad_value;
        tree[node] = lval > rval ? lval : rval;
        node--;
    }

    int sum_even = 0;
    i = 0;
    while (i < leaves) {
        if ((i & 1) == 0) {
            long long pos = (long long)leaf_base + (long long)i;
            if (pos < tree_len && tree[(int)pos] != pad_value) {
                sum_even += tree[(int)pos];
            }
        }
        i++;
    }

    return sum_even;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_max_tree(const int *src, int n, int *tree, int tree_len, int pad_value)
{
    if (src == 0 || tree == 0 || n <= 0 || tree_len <= 0) {
        return pad_value;
    }

    int leaves = 1;
    while (leaves < n && leaves < 1073741824) {
        leaves <<= 1;
    }
    if (leaves < n) {
        return pad_value;
    }

    int needed = leaves * 2 - 1;
    int limit = needed < tree_len ? needed : tree_len;

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(limit - i));
        vint32m8_t vpad = __riscv_vmv_v_x_i32m8((int32_t)pad_value, vl);
        __riscv_vse32_v_i32m8((int32_t *)(tree + i), vpad, vl);
        i += (int)vl;
    }

    int leaf_base = leaves - 1;
    int copy_n = n;
    {
        long long room = (long long)tree_len - (long long)leaf_base;
        if (room <= 0) {
            copy_n = 0;
        } else if ((long long)copy_n > room) {
            copy_n = (int)room;
        }
    }

    i = 0;
    while (i < copy_n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(copy_n - i));
        vint32m8_t vsrc = __riscv_vle32_v_i32m8((const int32_t *)(src + i), vl);
        vint32m8_t vmax = __riscv_vmax_vx_i32m8(vsrc, (int32_t)pad_value, vl);
        __riscv_vse32_v_i32m8((int32_t *)(tree + leaf_base + i), vmax, vl);
        i += (int)vl;
    }

    int node = leaf_base - 1;
    while (node >= 0) {
        int left = node * 2 + 1;
        int right = left + 1;
        int lval = left < tree_len ? tree[left] : pad_value;
        int rval = right < tree_len ? tree[right] : pad_value;
        tree[node] = lval > rval ? lval : rval;
        node--;
    }

    long long avail = (long long)tree_len - (long long)leaf_base;
    int leaf_limit = leaves;
    if (avail <= 0) {
        return 0;
    }
    if ((long long)leaf_limit > avail) {
        leaf_limit = (int)avail;
    }

    int even_count = (leaf_limit + 1) / 2;
    if (even_count <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m8((size_t)even_count);
    vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);
    ptrdiff_t stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);

    int e = 0;
    while (e < even_count) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(even_count - e));
        const int32_t *base = (const int32_t *)(tree + leaf_base + 2 * e);
        vint32m8_t vval = __riscv_vlse32_v_i32m8(base, stride, vl);
        vbool4_t m_keep = __riscv_vmsne_vx_i32m8_b4(vval, (int32_t)pad_value, vl);
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        vint32m8_t vadd = __riscv_vmerge_vvm_i32m8(vzero, vval, m_keep, vl);
        vacc = __riscv_vadd_vv_i32m8(vacc, vadd, vl);
        e += (int)vl;
    }

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vacc, v0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

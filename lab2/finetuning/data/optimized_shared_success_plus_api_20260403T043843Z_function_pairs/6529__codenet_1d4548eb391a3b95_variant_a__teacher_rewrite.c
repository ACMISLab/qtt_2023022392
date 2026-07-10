/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6529
 * Dataset record id: teacher::codenet_1d4548eb391a3b95_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d4548eb391a3b95_variant_a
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
int init_groups_with_stride_reduce(int n, int stride, int *parent, int *depth, int *set_size, const int *values, int threshold, long long *accepted_sum) {
    if (n <= 0 || parent == 0 || depth == 0 || set_size == 0 || values == 0 || accepted_sum == 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int i = 0;
    while (i < n) {
        parent[i] = i;
        depth[i] = 0;
        set_size[i] = 1;
        ++i;
    }

    long long sum = 0;
    int accepted = 0;
    for (i = 0; i < n; i += stride) {
        int x = *(values + i);
        if (x >= threshold) {
            sum += (long long)x;
            accepted += 1;
            if (i > 0 && values[i - 1] < x) {
                depth[i] += 1;
            }
        } else if (i >= stride) {
            int anchor = i - stride;
            int root = parent[anchor];
            parent[i] = root;
            set_size[root] += 1;
            set_size[i] = 0;
        }
    }

    *accepted_sum = sum;
    return accepted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_groups_with_stride_reduce(int n, int stride, int *parent, int *depth, int *set_size, const int *values, int threshold, long long *accepted_sum)
{
    if (n <= 0 || parent == 0 || depth == 0 || set_size == 0 || values == 0 || accepted_sum == 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t vindex = __riscv_vadd_vx_u32m4(vid, (uint32_t)i, vl);
        __riscv_vse32_v_u32m4((uint32_t *)(parent + i), vindex, vl);
        __riscv_vse32_v_i32m4(depth + i, __riscv_vmv_v_x_i32m4(0, vl), vl);
        __riscv_vse32_v_i32m4(set_size + i, __riscv_vmv_v_x_i32m4(1, vl), vl);
        i += (int)vl;
    }

    long long sum = 0;
    int accepted = 0;

    if (n > 0) {
        int x0 = values[0];
        if (x0 >= threshold) {
            sum += (long long)x0;
            accepted += 1;
        }
    }

    const int stride_elems = stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride_elems * (ptrdiff_t)sizeof(int);
    const int total_count = (n - 1) / stride_elems;
    if (total_count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m4((size_t)total_count);
        vuint32m4_t vcount = __riscv_vmv_v_x_u32m4(0, vlmax);
        vint64m8_t vsum = __riscv_vmv_v_x_i64m8(0, vlmax);

        for (int i = stride_elems; i < n; ) {
            int remaining = (int)(((long long)(n - i) + (long long)stride_elems - 1LL) / (long long)stride_elems);
            size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);

            vint32m4_t vx = __riscv_vlse32_v_i32m4(values + i, byte_stride, vl);
            vint32m4_t vprev = __riscv_vlse32_v_i32m4(values + (i - 1), byte_stride, vl);

            vbool8_t m_lt = __riscv_vmslt_vx_i32m4_b8(vx, threshold, vl);
            vbool8_t m_acc = __riscv_vmnot_m_b8(m_lt, vl);
            vbool8_t m_prev_lt = __riscv_vmslt_vv_i32m4_b8(vprev, vx, vl);
            vbool8_t m_depth = __riscv_vmand_mm_b8(m_acc, m_prev_lt, vl);

            vint32m4_t v_zero32 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t v_one32 = __riscv_vmv_v_x_i32m4(1, vl);
            vint32m4_t v_depth_store = __riscv_vmerge_vvm_i32m4(v_zero32, v_one32, m_depth, vl);
            __riscv_vsse32_v_i32m4(depth + i, byte_stride, v_depth_store, vl);

            vint32m4_t vx_masked = __riscv_vmerge_vvm_i32m4(v_zero32, vx, m_acc, vl);
            vint64m8_t vx64 = __riscv_vwadd_vx_i64m8(vx_masked, 0, vl);
            vsum = __riscv_vadd_vv_i64m8(vsum, vx64, vl);

            vuint32m4_t v_zero_u32 = __riscv_vmv_v_x_u32m4(0, vl);
            vuint32m4_t v_one_u32 = __riscv_vmv_v_x_u32m4(1, vl);
            vuint32m4_t v_inc = __riscv_vmerge_vvm_u32m4(v_zero_u32, v_one_u32, m_acc, vl);
            vcount = __riscv_vadd_vv_u32m4(vcount, v_inc, vl);

            i += (int)vl * stride_elems;
        }

        vint64m1_t v_zero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t v_red = __riscv_vredsum_vs_i64m8_i64m1(vsum, v_zero64, vlmax);
        int64_t sum_buf[1];
        __riscv_vse64_v_i64m1(sum_buf, v_red, 1);
        sum += (long long)sum_buf[0];

        vuint32m1_t v_zero32m1 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t v_redc = __riscv_vredsum_vs_u32m4_u32m1(vcount, v_zero32m1, vlmax);
        uint32_t cnt_buf[1];
        __riscv_vse32_v_u32m1(cnt_buf, v_redc, 1);
        accepted += (int)cnt_buf[0];
    }

    for (int i = 0; i < n; i += stride_elems) {
        int x = values[i];
        if (x < threshold && i >= stride_elems) {
            int anchor = i - stride_elems;
            int root = parent[anchor];
            parent[i] = root;
            set_size[root] += 1;
            set_size[i] = 0;
        }
    }

    *accepted_sum = sum;
    return accepted;
}

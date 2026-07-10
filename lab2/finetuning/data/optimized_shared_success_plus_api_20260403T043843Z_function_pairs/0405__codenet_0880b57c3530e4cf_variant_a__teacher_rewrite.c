/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0405
 * Dataset record id: teacher::codenet_0880b57c3530e4cf_variant_a::grounded_direct_v1
 * sample_id: codenet_0880b57c3530e4cf_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int update_stride_until_key(int *arr, int len, int key, int stride, int bias)
{
    if (arr == 0 || len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int last_index = len - 1;
    int saved_last = arr[last_index];
    int *last_ptr = arr + last_index;
    *last_ptr = key;

    int pos = 0;
    int prefix_sum = 0;
    while (*(arr + pos) != key) {
        if ((pos % stride) == 0) {
            int *v = arr + pos;
            if (*v < key) {
                *v += bias;
            } else {
                *v -= bias;
            }
        }
        prefix_sum += arr[pos];
        pos++;
    }

    *last_ptr = saved_last;

    if (pos == last_index && saved_last != key) {
        return -prefix_sum;
    }

    int k = stride - 1;
    if (k < 0) {
        k = 0;
    }

    int stride_sum = 0;
    while (k < len) {
        stride_sum += arr[k];
        k += stride;
    }

    return prefix_sum + stride_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_stride_until_key(int *arr, int len, int key, int stride, int bias)
{
    if (arr == 0 || len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int last_index = len - 1;
    int saved_last = arr[last_index];
    int *last_ptr = arr + last_index;
    *last_ptr = key;

    int pos = 0;
    int prefix_sum = 0;
    for (;;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - pos));
        vint32m1_t v = __riscv_vle32_v_i32m1(arr + pos, vl);

        vbool32_t mkey = __riscv_vmseq_vx_i32m1_b32(v, key, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t big = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);
        vuint32m1_t idx_or_big = __riscv_vmerge_vvm_u32m1(big, vid, mkey, vl);

        vuint32m1_t init_min = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);
        vuint32m1_t rmin = __riscv_vredminu_vs_u32m1_u32m1(idx_or_big, init_min, vl);
        uint32_t hit_u = __riscv_vmv_x_s_u32m1_u32(rmin);
        size_t hit = (hit_u == 0xFFFFFFFFu) ? vl : (size_t)hit_u;

        if (hit) {
            size_t vl2 = __riscv_vsetvl_e32m1(hit);
            vuint32m1_t lane = __riscv_vid_v_u32m1(vl2);
            vuint32m1_t gidx = __riscv_vadd_vx_u32m1(lane, (uint32_t)pos, vl2);
            vuint32m1_t rem = __riscv_vremu_vx_u32m1(gidx, (uint32_t)stride, vl2);
            vbool32_t mupd = __riscv_vmseq_vx_u32m1_b32(rem, 0, vl2);

            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, key, vl2);
            vint32m1_t vbias = __riscv_vmv_v_x_i32m1(bias, vl2);
            vint32m1_t vadd = __riscv_vadd_vv_i32m1(v, vbias, vl2);
            vint32m1_t vsub = __riscv_vsub_vv_i32m1(v, vbias, vl2);
            vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vsub, vadd, mlt, vl2);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(v, vadj, mupd, vl2);

            __riscv_vse32_v_i32m1(arr + pos, vout, vl2);
            vint32m1_t vs0 = __riscv_vmv_v_x_i32m1(0, vl2);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vout, vs0, vl2);
            prefix_sum += __riscv_vmv_x_s_i32m1_i32(vsum);
        }

        if (hit != vl) {
            pos += (int)hit;
            break;
        }
        pos += (int)vl;
    }

    *last_ptr = saved_last;

    if (pos == last_index && saved_last != key) {
        return -prefix_sum;
    }

    int k = stride - 1;
    if (k < 0) {
        k = 0;
    }

    int stride_sum = 0;
    if (k < len) {
        int count = ((len - 1 - k) / stride) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int processed = 0;
        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(arr + k + processed * stride, byte_stride, vl);
            vint32m1_t vs0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vs, vs0, vl);
            stride_sum += __riscv_vmv_x_s_i32m1_i32(vsum);
            processed += (int)vl;
        }
    }

    return prefix_sum + stride_sum;
}

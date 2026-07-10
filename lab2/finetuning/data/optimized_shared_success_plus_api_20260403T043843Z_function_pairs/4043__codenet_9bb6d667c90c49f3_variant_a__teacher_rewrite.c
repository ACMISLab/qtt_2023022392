/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4043
 * Dataset record id: teacher::codenet_9bb6d667c90c49f3_variant_a::grounded_direct_v1
 * sample_id: codenet_9bb6d667c90c49f3_variant_a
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
void compute_strided_hotspot_cost(const int *arr, int length, int stride, int threshold, long long *cost) {
    if (!arr || !cost || length <= 0 || stride <= 0) {
        return;
    }

    long long right_count = 0;
    long long right_index_sum = 0;
    for (int i = 0; i < length; ++i) {
        if (arr[i * stride] > threshold) {
            right_count += 1;
            right_index_sum += i;
        }
    }

    long long left_count = 0;
    long long left_index_sum = 0;
    for (int i = 0; i < length; ++i) {
        int v = arr[i * stride];
        if (v > threshold) {
            right_count -= 1;
            right_index_sum -= i;
        }

        long long left_cost = (long long)i * left_count - left_index_sum;
        long long right_cost = right_index_sum - (long long)i * right_count;
        cost[i] = left_cost + right_cost;

        if (v > threshold) {
            left_count += 1;
            left_index_sum += i;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_strided_hotspot_cost(const int *arr, int length, int stride, int threshold, long long *cost)
{
    if (!arr || !cost || length <= 0 || stride <= 0) {
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vcount = __riscv_vwadd_vv_i64m2(vzero32, vzero32, vlmax);
    vint64m2_t vidxsum = __riscv_vwadd_vv_i64m2(vzero32, vzero32, vlmax);

    for (int i = 0; i < length;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
        vint32m1_t vactive = __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl);
        vcount = __riscv_vwadd_wv_i64m2(vcount, vactive, vl);

        vuint32m1_t vidu = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vidu, (uint32_t)i, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint32m1_t vsel = __riscv_vmul_vv_i32m1(vidx, vactive, vl);
        vidxsum = __riscv_vwadd_wv_i64m2(vidxsum, vsel, vl);

        i += (int)vl;
    }

    size_t vl64 = __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl64);
    vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t red_count = __riscv_vredsum_vs_i64m2_i64m1(vcount, vzero64, vl64);
    vint64m1_t red_idx = __riscv_vredsum_vs_i64m2_i64m1(vidxsum, vzero64, vl64);

    int64_t count_buf[1];
    int64_t idx_buf[1];
    size_t one = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(count_buf, red_count, one);
    __riscv_vse64_v_i64m1(idx_buf, red_idx, one);

    long long right_count = (long long)count_buf[0];
    long long right_index_sum = (long long)idx_buf[0];

    long long left_count = 0;
    long long left_index_sum = 0;
    const int *p = arr;
    for (int i = 0; i < length; ++i, p += stride) {
        int v = *p;
        if (v > threshold) {
            right_count -= 1;
            right_index_sum -= i;
        }

        long long li = (long long)i;
        long long left_cost = li * left_count - left_index_sum;
        long long right_cost = right_index_sum - li * right_count;
        cost[i] = left_cost + right_cost;

        if (v > threshold) {
            left_count += 1;
            left_index_sum += i;
        }
    }
}

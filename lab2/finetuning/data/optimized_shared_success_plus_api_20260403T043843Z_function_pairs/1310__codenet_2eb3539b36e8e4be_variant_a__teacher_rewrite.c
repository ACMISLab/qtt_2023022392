/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1310
 * Dataset record id: teacher::codenet_2eb3539b36e8e4be_variant_a::grounded_direct_v1
 * sample_id: codenet_2eb3539b36e8e4be_variant_a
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
int reduce_rising_stride(const int *arr, int size, int stride, int threshold, long long *score_out) {
    if (arr == 0 || score_out == 0 || size <= 0 || stride <= 0) {
        return -1;
    }

    int i = 0;
    int kept = 0;
    long long score = 0;

    while (i < size) {
        int value = arr[i];
        int probe = i + stride;

        if (probe < size && arr[probe] > value) {
            value = arr[probe];
            i = probe;
        } else {
            i += 1;
        }

        if (value >= threshold) {
            score += (long long)value;
            kept += 1;
        } else {
            score -= (long long)(threshold - value);
        }
    }

    *score_out = score;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_rising_stride(const int *arr, int size, int stride, int threshold, long long *score_out)
{
    if (arr == 0 || score_out == 0 || size <= 0 || stride <= 0) {
        return -1;
    }

    int chosen[size];
    int next_idx[size];

    int limit = size - stride;
    int idx = 0;
    while (idx < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - idx));
        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(arr + idx), vl);
        vint32m1_t vprobe = __riscv_vle32_v_i32m1((const int32_t *)(arr + idx + stride), vl);

        vbool32_t mjump = __riscv_vmsgt_vv_i32m1_b32(vprobe, vcur, vl);
        vint32m1_t vchosen = __riscv_vmax_vv_i32m1(vcur, vprobe, vl);
        __riscv_vse32_v_i32m1((int32_t *)(chosen + idx), vchosen, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
        vuint32m1_t vnext = __riscv_vadd_vx_u32m1(vpos, 1u, vl);
        if (stride != 1) {
            vnext = __riscv_vadd_vx_u32m1_m(mjump, vnext, (uint32_t)(stride - 1), vl);
        }
        __riscv_vse32_v_u32m1((uint32_t *)(next_idx + idx), vnext, vl);

        idx += (int)vl;
    }

    while (idx < size) {
        chosen[idx] = arr[idx];
        next_idx[idx] = idx + 1;
        idx += 1;
    }

    int i = 0;
    int kept = 0;
    long long score = 0;

    while (i < size) {
        int value = chosen[i];
        if (value >= threshold) {
            score += (long long)value;
            kept += 1;
        } else {
            score -= (long long)(threshold - value);
        }
        i = next_idx[i];
    }

    *score_out = score;
    return kept;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6641
 * Dataset record id: teacher::codenet_0ed5760558e7f5b5_variant_a::grounded_direct_v1
 * sample_id: codenet_0ed5760558e7f5b5_variant_a
 * split: val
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
int find_first_stride_prefix_above(const int *a, int n, int stride, int floor_value, long long threshold)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int left = 0;
    int right = (n - 1) / stride;
    int found = -1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        long long reduced = 0;
        int t = 0;

        while (t <= mid) {
            int idx = t * stride;
            int cur = a[idx];
            if (cur > floor_value) {
                reduced += (long long)(cur - floor_value);
            }
            t++;
        }

        if (reduced >= threshold) {
            found = mid * stride;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_first_stride_prefix_above(const int *a, int n, int stride, int floor_value, long long threshold)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int left = 0;
    int right = (n - 1) / stride;
    int found = -1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (left <= right) {
        int mid = left + (right - left) / 2;
        int count = mid + 1;

        size_t vl = __riscv_vsetvl_e32m4((size_t)count);
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vl);

        int t = 0;
        while (t < count) {
            int remaining = count - t;
            vbool8_t mvalid = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)remaining, vl);

            const int *base = a + (ptrdiff_t)t * (ptrdiff_t)stride;
            vint32m4_t vcur = __riscv_vmv_v_x_i32m4(0, vl);
            vcur = __riscv_vlse32_v_i32m4_m(mvalid, (const int32_t *)base, byte_stride, vl);

            vbool8_t mgt = __riscv_vmsgt_vx_i32m4_b8(vcur, floor_value, vl);
            vbool8_t muse = __riscv_vmand_mm_b8(mgt, mvalid, vl);

            if (__riscv_vfirst_m_b8(muse, vl) >= 0) {
                vint32m4_t vdiff = __riscv_vsub_vx_i32m4(vcur, floor_value, vl);
                vint64m8_t vdiff64 = __riscv_vwmul_vx_i64m8(vdiff, 1, vl);
                vacc = __riscv_vadd_vv_i64m8_m(muse, vacc, vdiff64, vl);
            }

            t += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m8_i64m1(vacc, vzero, vl);
        int64_t reduced64 = 0;
        __riscv_vse64_v_i64m1(&reduced64, vred, 1);
        long long reduced = (long long)reduced64;

        if (reduced >= threshold) {
            found = mid * stride;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }

    return found;
}

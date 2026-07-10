/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6928
 * Dataset record id: teacher::codenet_84695d2c42d23620_variant_a::grounded_direct_v1
 * sample_id: codenet_84695d2c42d23620_variant_a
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
int insert_sorted_stride_and_score(int *data, int len, int cap, int stride, int value, long long *score)
{
    if (data == 0 || cap <= 0 || stride <= 0) {
        return 0;
    }

    if (len < 0) {
        len = 0;
    } else if (len > cap) {
        len = cap;
    }

    int pos = len;
    for (int i = 0; i < len; ++i) {
        if (*(data + i * stride) > value) {
            pos = i;
            break;
        }
    }

    int new_len = (len < cap) ? (len + 1) : cap;

    for (int i = new_len - 1; i > pos; --i) {
        *(data + i * stride) = *(data + (i - 1) * stride);
    }

    if (pos < cap) {
        *(data + pos * stride) = value;
    }

    if (score != 0) {
        long long acc = 0;
        for (int i = 0; i < new_len; ++i) {
            acc += (long long)(i + 1) * (*(data + i * stride));
        }
        *score = acc;
    }

    return new_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insert_sorted_stride_and_score(int *data, int len, int cap, int stride, int value, long long *score)
{
    if (data == 0 || cap <= 0 || stride <= 0) {
        return 0;
    }

    if (len < 0) {
        len = 0;
    } else if (len > cap) {
        len = cap;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int pos = len;
    {
        int i = 0;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t v = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, value, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                pos = i + (int)first;
                break;
            }
            i += (int)vl;
        }
    }

    int new_len = (len < cap) ? (len + 1) : cap;

    if (new_len - 1 > pos) {
        int i = new_len - 1;
        while (i > pos) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i - pos));
            int start = i - (int)vl + 1;
            vint32m1_t moved = __riscv_vlse32_v_i32m1(data + (start - 1) * stride, byte_stride, vl);
            __riscv_vsse32_v_i32m1(data + start * stride, byte_stride, moved, vl);
            i = start - 1;
        }
    }

    if (pos < cap) {
        *(data + pos * stride) = value;
    }

    if (score != 0) {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < new_len) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(new_len - i));

            vint32m1_t vdata =
                __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
            vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)(i + 1), vl);

            vint64m2_t vprod = __riscv_vwmulsu_vv_i64m2(vdata, vidx, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
            i += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        *score = __riscv_vmv_x_s_i64m1_i64(vsum);
    }

    return new_len;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1942
 * Dataset record id: teacher::codenet_45b36688882108db_variant_a::grounded_direct_v1
 * sample_id: codenet_45b36688882108db_variant_a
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
int fuse_stride_reduce(const int *input, int *filtered, int length, int stride, int limit)
{
    int i, out_count = 0;
    int total = 0;
    int prev = 0;
    int abs_limit = limit >= 0 ? limit : -limit;

    if (length <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (abs_limit == 0) abs_limit = 1;

    for (i = 0; i < length; i += stride)
    {
        int v = *(input + i);

        if (v > abs_limit) {
            v = abs_limit + (v - abs_limit) / 3;
        } else if (v < -abs_limit) {
            v = -abs_limit + (v + abs_limit) / 3;
        }

        if (out_count > 0) {
            int diff = v - prev;
            if (diff < 0) diff = -diff;
            if (diff > abs_limit / 2 + 1) {
                v = (v + prev) / 2;
            }
        }

        *(filtered + out_count) = v;
        total += v;
        prev = v;
        out_count++;
    }

    for (i = 0; i < out_count; i++)
    {
        int w = (i % 3) + 1;
        if ((i & 1) == 0) {
            total += filtered[i] / w;
        } else {
            total -= filtered[i] / w;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_stride_reduce(const int *input, int *filtered, int length, int stride, int limit)
{
    if (length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int abs_limit = (limit >= 0) ? limit : -limit;
    if (abs_limit == 0) {
        abs_limit = 1;
    }

    const int out_count = (length + stride - 1) / stride;

    int total = 0;
    int prev = 0;

    const int *p = input;
    for (int out = 0; out < out_count; ++out, p += stride) {
        int v = *p;

        if (v > abs_limit) {
            v = abs_limit + (v - abs_limit) / 3;
        } else if (v < -abs_limit) {
            v = -abs_limit + (v + abs_limit) / 3;
        }

        if (out > 0) {
            int diff = v - prev;
            diff = (diff < 0) ? -diff : diff;
            if (diff > abs_limit / 2 + 1) {
                v = (v + prev) / 2;
            }
        }

        filtered[out] = v;
        total += v;
        prev = v;
    }

    if (out_count <= 0) {
        return total;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)out_count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < out_count) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(out_count - i));
        const vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(filtered + i), vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        const vuint32m1_t rem3 = __riscv_vremu_vx_u32m1(idx, 3u, vl);
        const vuint32m1_t w_u = __riscv_vadd_vx_u32m1(rem3, 1u, vl);
        const vint32m1_t w = __riscv_vreinterpret_v_u32m1_i32m1(w_u);

        const vint32m1_t q = __riscv_vdiv_vv_i32m1(vf, w, vl);

        const vuint32m1_t odd01 = __riscv_vand_vx_u32m1(idx, 1u, vl);
        const vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(odd01, 1u, vl);

        const vint32m1_t q_neg = __riscv_vneg_v_i32m1(q, vl);
        const vint32m1_t q_signed = __riscv_vmerge_vvm_i32m1(q, q_neg, m_odd, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, q_signed, vl);
        i += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    total += __riscv_vmv_x_s_i32m1_i32(v_red);

    return total;
}

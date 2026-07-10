/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5369
 * Dataset record id: teacher::codenet_d5a623cda2b2cf2b_variant_a::grounded_direct_v1
 * sample_id: codenet_d5a623cda2b2cf2b_variant_a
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
int shift_insert_and_stride_accumulate(int *values, int len, int index, int to_left, int inserted, int stride, int bias, int limit) {
    if (values == 0 || len <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    if (index < 0) {
        index = 0;
    } else if (index >= len) {
        index = len - 1;
    }

    int insert_pos = to_left ? index : index + 1;
    if (insert_pos >= len) {
        insert_pos = len - 1;
    }

    for (int i = len - 2; i >= insert_pos; --i) {
        *(values + i + 1) = *(values + i);
    }
    values[insert_pos] = inserted;

    int acc = 0;
    for (int i = 0; i < len; i += stride) {
        int v = values[i];
        if (v > limit) {
            v -= (i & 1) ? 2 : 1;
        } else {
            v += bias;
        }
        values[i] = v;
        acc += v;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shift_insert_and_stride_accumulate(int *values, int len, int index, int to_left, int inserted, int stride, int bias, int limit)
{
    if (values == 0 || len <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    if (index < 0) {
        index = 0;
    } else if (index >= len) {
        index = len - 1;
    }

    int insert_pos = to_left ? index : index + 1;
    if (insert_pos >= len) {
        insert_pos = len - 1;
    }

    for (int i = len - 2; i >= insert_pos; --i) {
        values[i + 1] = values[i];
    }
    values[insert_pos] = inserted;

    const int count = (len - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < count; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const vint32m1_t vs = __riscv_vlse32_v_i32m1(values + k * stride, byte_stride, vl);

        const vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vl);
        const vbool32_t mask_gt = __riscv_vmslt_vv_i32m1_b32(vlimit, vs, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        const vuint32m1_t vi = __riscv_vmul_vx_u32m1(vk, (uint32_t)stride, vl);
        const vuint32m1_t vpar = __riscv_vand_vx_u32m1(vi, 1, vl);
        const vbool32_t mask_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0, vl);

        const vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
        const vint32m1_t vsub = __riscv_vmerge_vxm_i32m1(vones, 2, mask_odd, vl);
        const vint32m1_t vgt = __riscv_vsub_vv_i32m1(vs, vsub, vl);
        const vint32m1_t vle = __riscv_vadd_vx_i32m1(vs, bias, vl);
        const vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vle, vgt, mask_gt, vl);

        __riscv_vsse32_v_i32m1(values + k * stride, byte_stride, vnew, vl);

        const vint64m2_t vnew64 = __riscv_vsext_vf2_i64m2(vnew, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vnew64, vl);
        k += (int)vl;
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t acc64 = 0;
    __riscv_vse64_v_i64m1(&acc64, vred, 1);
    return (int)acc64;
}

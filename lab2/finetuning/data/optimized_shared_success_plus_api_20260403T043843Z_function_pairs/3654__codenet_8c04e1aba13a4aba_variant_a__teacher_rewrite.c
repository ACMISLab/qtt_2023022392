/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3654
 * Dataset record id: teacher::codenet_8c04e1aba13a4aba_variant_a::grounded_direct_v1
 * sample_id: codenet_8c04e1aba13a4aba_variant_a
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
int strided_min_reduce(const int *data, int length, int offset, int stride, int *min_index)
{
    if (data == 0 || min_index == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    if (offset < 0) {
        offset = 0;
    }
    if (offset >= length) {
        *min_index = -1;
        return 0;
    }

    int i = offset;
    int best_i = i;
    int best_v = data[i];
    i += stride;

    while (i < length) {
        int v = data[i];
        if (v < best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
        i += stride;
    }

    *min_index = best_i;
    return best_v;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_min_reduce(const int *data, int length, int offset, int stride, int *min_index)
{
    if (data == 0 || min_index == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    if (offset < 0) {
        offset = 0;
    }
    if (offset >= length) {
        *min_index = -1;
        return 0;
    }

    int count = 1 + (length - 1 - offset) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vbest = __riscv_vmv_v_x_i64m2(0x7fffffffffffffffLL, vlmax);

    int processed = 0;
    while (processed < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
        const int *base = data + offset + processed * stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vmul_vx_u32m1(vid, (unsigned int)stride, vl);
        vid = __riscv_vadd_vx_u32m1(vid, (unsigned int)(offset + processed * stride), vl);

        vint64m2_t vval = __riscv_vwadd_vx_i64m2(vs, 0, vl);
        vval = __riscv_vsll_vx_i64m2(vval, 32, vl);

        vint32m1_t vid_s = __riscv_vreinterpret_v_u32m1_i32m1(vid);
        vint64m2_t vid64 = __riscv_vwadd_vx_i64m2(vid_s, 0, vl);
        vint64m2_t vkey = __riscv_vor_vv_i64m2(vval, vid64, vl);

        vbest = __riscv_vmin_vv_i64m2_tu(vbest, vbest, vkey, vl);
        processed += (int)vl;
    }

    vint64m1_t red =
        __riscv_vredmin_vs_i64m2_i64m1(vbest, __riscv_vmv_v_x_i64m1(0x7fffffffffffffffLL, 1), vlmax);
    long long best_key = __riscv_vmv_x_s_i64m1_i64(red);
    int best_v = (int)(best_key >> 32);
    int best_i = (int)(unsigned int)best_key;

    *min_index = best_i;
    return best_v;
}

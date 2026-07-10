/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1268
 * Dataset record id: teacher::codenet_2d5ab18d965f533e_variant_a::grounded_direct_v1
 * sample_id: codenet_2d5ab18d965f533e_variant_a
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
int transform_digits_with_stride(const int *digits, int digitsSize, int stride, int *out, int outCap)
{
    if (!digits || !out || digitsSize <= 0 || outCap <= 0 || stride <= 0) {
        return 0;
    }

    int checksum = 0;
    for (int i = 0; i < digitsSize; i += stride) {
        int v = digits[i];
        if (v < 0) {
            v = -v;
        }
        checksum += v;
    }

    int write = 0;
    out[write++] = checksum % 10;

    for (int i = 0; i < digitsSize && write < outCap; ++i) {
        int v = digits[i];
        if ((i % stride) == 0) {
            if (v > 9) {
                v = 9;
            } else if (v < 0) {
                v = 0;
            }
        }
        out[write++] = v;
    }

    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_digits_with_stride(const int *digits, int digitsSize, int stride, int *out, int outCap)
{
    if (!digits || !out || digitsSize <= 0 || outCap <= 0 || stride <= 0) {
        return 0;
    }

    int sampled = 1 + (digitsSize - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid32 = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero32;

    for (int i = 0; i < sampled; i += (int)vlmax) {
        int remaining = sampled - i;
        const int *base = digits + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vx;
        if (remaining >= (int)vlmax) {
            vx = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
        } else {
            vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid32, (uint32_t)remaining, vlmax);
            vx = __riscv_vlse32_v_i32m1_m(mask, base, byte_stride, vlmax);
            vx = __riscv_vmerge_vvm_i32m1(vzero32, vx, mask, vlmax);
        }

        vbool32_t mneg0 = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, __riscv_vneg_v_i32m1(vx, vlmax), mneg0, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vabs, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero32, vlmax);
    int checksum = 0;
    __riscv_vse32_v_i32m1(&checksum, vred, 1);

    int write = 0;
    out[write++] = checksum % 10;

    int count = digitsSize;
    if (count > outCap - 1) {
        count = outCap - 1;
    }

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1(digits + i, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(unsigned int)i, vl);
        vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vidx, (uint32_t)(unsigned int)stride, vl);
        vbool32_t mmul = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);

        vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vin, 0, vl);
        vclamp = __riscv_vmin_vx_i32m1(vclamp, 9, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vin, vclamp, mmul, vl);

        __riscv_vse32_v_i32m1(out + write, vout, vl);
        i += (int)vl;
        write += (int)vl;
    }

    return write;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2500
 * Dataset record id: teacher::codenet_5a9a39d0f5ee152e_variant_a::grounded_direct_v1
 * sample_id: codenet_5a9a39d0f5ee152e_variant_a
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
unsigned long mismatch_energy_stride(const int *a, const int *b, unsigned long n,
                                     unsigned long stride, unsigned int tolerance,
                                     unsigned long *hist, unsigned long hist_size) {
    unsigned long energy = 0;
    if (stride == 0) {
        return 0;
    }

    for (unsigned long i = 0; i < n; i += stride) {
        long long delta = (long long)*(a + i) - (long long)*(b + i);
        unsigned long mag = (delta < 0) ? (unsigned long)(-delta) : (unsigned long)delta;

        if (mag > (unsigned long)tolerance) {
            unsigned long excess = mag - (unsigned long)tolerance;
            energy += excess;

            if (hist != 0 && hist_size != 0) {
                unsigned long bin = excess % hist_size;
                hist[bin] += 1;
            }
        }
    }

    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long mismatch_energy_stride(const int *a, const int *b, unsigned long n, unsigned long stride, unsigned int tolerance, unsigned long *hist, unsigned long hist_size)
{
    if (stride == 0 || n == 0) {
        return 0;
    }

    unsigned long count = (n - 1UL) / stride + 1UL;
    if (count == 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);

    unsigned long energy_scalar = 0;
    unsigned long hist0_add = 0;

    unsigned long k = 0;
    for (; k + (unsigned long)vl <= count; k += (unsigned long)vl) {
        const int32_t *pa = (const int32_t *)(a + k * stride);
        const int32_t *pb = (const int32_t *)(b + k * stride);
        vint32m1_t va = __riscv_vlse32_v_i32m1(pa, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, byte_stride, vl);

        vint64m2_t vdelta = __riscv_vwsub_vv_i64m2(va, vb, vl);
        vint64m2_t vsign = __riscv_vsra_vx_i64m2(vdelta, 63, vl);
        vint64m2_t vabs = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vdelta, vsign, vl), vsign, vl);
        vint64m2_t vexc = __riscv_vsub_vx_i64m2(vabs, (long long)tolerance, vl);
        vexc = __riscv_vmax_vx_i64m2(vexc, 0, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vexc, vl);

        if (hist != 0 && hist_size != 0) {
            vbool32_t mm = __riscv_vmsne_vx_i64m2_b32(vexc, 0, vl);
            if (hist_size == 1) {
                hist0_add += (unsigned long)__riscv_vcpop_m_b32(mm, vl);
            } else {
                vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
                for (;;) {
                    long pos = __riscv_vfirst_m_b32(mm, vl);
                    if (pos < 0) {
                        break;
                    }
                    vint64m2_t vsl = __riscv_vslidedown_vx_i64m2(vexc, (size_t)pos, vl);
                    unsigned long excess = (unsigned long)__riscv_vmv_x_s_i64m2_i64(vsl);
                    unsigned long bin = excess % hist_size;
                    hist[bin] += 1UL;
                    vbool32_t one = __riscv_vmseq_vx_u64m2_b32(vid, (unsigned long)pos, vl);
                    mm = __riscv_vmandn_mm_b32(mm, one, vl);
                }
            }
        }
    }

    if (hist != 0 && hist_size == 1) {
        hist[0] += hist0_add;
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
    unsigned long energy_vec = (unsigned long)__riscv_vmv_x_s_i64m1_i64(red);

    for (; k < count; ++k) {
        unsigned long i = k * stride;
        long long delta = (long long)a[i] - (long long)b[i];
        unsigned long mag = (delta < 0) ? (unsigned long)(-delta) : (unsigned long)delta;
        if (mag > (unsigned long)tolerance) {
            unsigned long excess = mag - (unsigned long)tolerance;
            energy_scalar += excess;
            if (hist != 0 && hist_size != 0) {
                unsigned long bin = excess % hist_size;
                hist[bin] += 1UL;
            }
        }
    }

    return energy_vec + energy_scalar;
}

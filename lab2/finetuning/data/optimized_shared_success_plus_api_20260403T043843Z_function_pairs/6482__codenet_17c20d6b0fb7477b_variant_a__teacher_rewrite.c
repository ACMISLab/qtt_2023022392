/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6482
 * Dataset record id: teacher::codenet_17c20d6b0fb7477b_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_17c20d6b0fb7477b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int evaluate_stride_quadruples(const int *data, int length, int stride, int target, int *bins, int bin_count) {
    if (data == 0 || bins == 0 || length <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count; ++i) {
        bins[i] = 0;
    }

    int monotonic_nonneg = 1;
    int last = 0;
    int has_last = 0;
    for (int i = 0; i < length; i += stride) {
        int v = *(data + i);
        if (v < 0 || (has_last && v < last)) {
            monotonic_nonneg = 0;
            break;
        }
        last = v;
        has_last = 1;
    }

    int matches = 0;
    for (int a = 0; a < length; a += stride) {
        int va = *(data + a);
        for (int b = a + stride; b < length; b += stride) {
            int s2 = va + *(data + b);
            if (monotonic_nonneg && s2 > target) {
                break;
            }
            for (int c = b + stride; c < length; c += stride) {
                int s3 = s2 + *(data + c);
                if (monotonic_nonneg && s3 > target) {
                    break;
                }
                for (int d = c + stride; d < length; d += stride) {
                    int sum = s3 + *(data + d);
                    if (sum == target) {
                        int lane = ((a / stride) + (b / stride) + (c / stride) + (d / stride)) % bin_count;
                        bins[lane] += 1;
                        matches += 1;
                    } else if (monotonic_nonneg && sum > target) {
                        break;
                    }
                }
            }
        }
    }

    int reduction = 0;
    for (int i = 0; i < bin_count; ++i) {
        int v = bins[i];
        if ((i & 1) == 0) {
            reduction += v;
        } else if (v > 2) {
            bins[i] = v - 1;
            reduction += bins[i];
        }
    }

    return matches + reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_stride_quadruples(const int *data, int length, int stride, int target, int *bins, int bin_count)
{
    if (data == 0 || bins == 0 || length <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(bins + i, vz, vl);
        i += (int)vl;
    }

    int monotonic_nonneg = 1;
    int last = 0;
    int has_last = 0;
    int sample_count = ((length - 1) / stride) + 1;
    for (int idx = 0; idx < sample_count && monotonic_nonneg; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - idx));
        const int *base = data + (ptrdiff_t)idx * (ptrdiff_t)stride;

        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        if (__riscv_vfirst_m_b32(mneg, vl) >= 0) {
            monotonic_nonneg = 0;
            break;
        }

        if (vl > 1) {
            vint32m1_t vnext = __riscv_vslidedown_vx_i32m1(vv, 1, vl);
            vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vnext, vv, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)(vl - 1), vl);
            mlt = __riscv_vmand_mm_b32(mlt, mvalid, vl);
            if (__riscv_vfirst_m_b32(mlt, vl) >= 0) {
                monotonic_nonneg = 0;
                break;
            }
        }

        int first = base[0];
        if (has_last && first < last) {
            monotonic_nonneg = 0;
            break;
        }
        last = base[(ptrdiff_t)(vl - 1) * (ptrdiff_t)stride];
        has_last = 1;

        idx += (int)vl;
    }

    int matches = 0;
    for (int a = 0, a_div = 0; a < length; a += stride, ++a_div) {
        int va = *(data + a);
        for (int b = a + stride, b_div = a_div + 1; b < length; b += stride, ++b_div) {
            int s2 = va + *(data + b);
            if (monotonic_nonneg && s2 > target) {
                break;
            }
            for (int c = b + stride, c_div = b_div + 1; c < length; c += stride, ++c_div) {
                int s3 = s2 + *(data + c);
                if (monotonic_nonneg && s3 > target) {
                    break;
                }

                int d = c + stride;
                int d_div = c_div + 1;
                while (d < length) {
                    int remaining = ((length - 1 - d) / stride) + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vd = __riscv_vlse32_v_i32m1(data + d, byte_stride, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vd, s3, vl);
                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    long pos = __riscv_vfirst_m_b32(meq, vl);
                    if (pos >= 0) {
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        do {
                            int lane_idx = a_div + b_div + c_div + d_div + (int)pos;
                            int bin_lane = lane_idx % bin_count;
                            bins[bin_lane] += 1;
                            matches += 1;

                            vbool32_t mpos = __riscv_vmseq_vx_u32m1_b32(vid, (unsigned)pos, vl);
                            meq = __riscv_vmand_mm_b32(meq, __riscv_vmnot_m_b32(mpos, vl), vl);
                            pos = __riscv_vfirst_m_b32(meq, vl);
                        } while (pos >= 0);
                    }

                    if (monotonic_nonneg) {
                        int last_sum = s3 + data[d + (ptrdiff_t)(vl - 1) * (ptrdiff_t)stride];
                        if (last_sum > target) {
                            break;
                        }
                    }

                    d += (int)vl * stride;
                    d_div += (int)vl;
                }
            }
        }
    }

    int reduction = 0;
    for (int i = 0; i < bin_count; ++i) {
        int v = bins[i];
        if ((i & 1) == 0) {
            reduction += v;
        } else if (v > 2) {
            bins[i] = v - 1;
            reduction += bins[i];
        }
    }

    return matches + reduction;
}

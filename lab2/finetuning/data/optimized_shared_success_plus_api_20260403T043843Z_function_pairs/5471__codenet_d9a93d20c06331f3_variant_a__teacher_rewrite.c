/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5471
 * Dataset record id: teacher::codenet_d9a93d20c06331f3_variant_a::grounded_direct_v1
 * sample_id: codenet_d9a93d20c06331f3_variant_a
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
long long stabilize_stride_segments(int *data, int n, int gap, int low, int high)
{
    int i, j, base;
    long long score = 0;

    if (data == 0 || n <= 0) {
        return 0;
    }

    if (gap <= 0) {
        gap = 1;
    }

    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    for (i = gap; i < n; ++i) {
        int key = data[i];

        if (key < low) {
            key = low;
        } else if (key > high) {
            key = high;
        }

        j = i;
        while (j >= gap) {
            int prev = data[j - gap];
            if (prev <= key) {
                break;
            }

            if (prev < low) {
                prev = low;
            } else if (prev > high) {
                prev = high;
            }

            data[j] = prev;
            j -= gap;
        }

        data[j] = key;
    }

    for (base = 0; base < gap && base < n; ++base) {
        int segment_min = data[base];

        if (segment_min < low) {
            segment_min = low;
        } else if (segment_min > high) {
            segment_min = high;
        }

        for (i = base; i < n; i += gap) {
            int v = data[i];

            if (v < low) {
                v = low;
                data[i] = low;
            } else if (v > high) {
                v = high;
                data[i] = high;
            }

            if (v < segment_min) {
                segment_min = v;
            }

            score += (long long)(v - segment_min);

            if (((i - base) / gap) % 2 == 1 && i + gap < n && data[i + gap] < v) {
                data[i] = (v + data[i + gap]) / 2;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stabilize_stride_segments(int *data, int n, int gap, int low, int high)
{
    int i, j, base;
    long long score = 0;

    if (data == 0 || n <= 0) {
        return 0;
    }

    if (gap <= 0) {
        gap = 1;
    }

    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    for (i = gap; i < n; ++i) {
        int key = data[i];

        if (key < low) {
            key = low;
        } else if (key > high) {
            key = high;
        }

        j = i;
        while (j >= gap) {
            int prev = data[j - gap];
            if (prev <= key) {
                break;
            }

            if (prev < low) {
                prev = low;
            } else if (prev > high) {
                prev = high;
            }

            data[j] = prev;
            j -= gap;
        }

        data[j] = key;
    }

    for (base = 0; base < gap && base < n; ++base) {
        int segment_min = data[base];

        if (segment_min < low) {
            segment_min = low;
        } else if (segment_min > high) {
            segment_min = high;
        }

        ptrdiff_t stride_bytes = (ptrdiff_t)gap * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int idx = base;
        int step = 0;

        while (idx < n) {
            size_t remaining = (size_t)(((n - 1 - idx) / gap) + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            vint32m1_t vorig = __riscv_vlse32_v_i32m1(&data[idx], stride_bytes, vl);
            vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vorig, low, vl);
            vclamp = __riscv_vmin_vx_i32m1(vclamp, high, vl);

            vint32m1_t vpmin = vclamp;
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t vfill = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vfill, vpmin, off, vl);
                vpmin = __riscv_vmin_vv_i32m1(vpmin, vshift, vl);
            }
            vpmin = __riscv_vmin_vx_i32m1(vpmin, segment_min, vl);

            vint64m2_t vdiff = __riscv_vwsub_vv_i64m2(vclamp, vpmin, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vdiff, vl);

            vbool32_t mask_next;
            if (idx + gap >= n) {
                mask_next = __riscv_vmsltu_vx_u32m1_b32(vid, 0u, vl);
            } else if (idx + (int)vl * gap < n) {
                mask_next = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)vl, vl);
            } else {
                mask_next = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)(vl - 1), vl);
            }

            vint32m1_t vnext = __riscv_vmv_v_x_i32m1(0, vl);
            if (idx + gap < n) {
                vnext = __riscv_vlse32_v_i32m1_m(mask_next, &data[idx + gap], stride_bytes, vl);
            }

            vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (unsigned)step, vl);
            vstep = __riscv_vand_vx_u32m1(vstep, 1u, vl);
            vbool32_t mask_odd = __riscv_vmsne_vx_u32m1_b32(vstep, 0u, vl);

            vbool32_t mask_lt = __riscv_vmslt_vv_i32m1_b32(vnext, vclamp, vl);
            vbool32_t mask_avg = __riscv_vmand_mm_b32(mask_next, mask_lt, vl);
            mask_avg = __riscv_vmand_mm_b32(mask_avg, mask_odd, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vclamp, vnext, vl);
            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, 2, vl);
            vint32m1_t vstore = __riscv_vmerge_vvm_i32m1(vclamp, vavg, mask_avg, vl);
            __riscv_vsse32_v_i32m1(&data[idx], stride_bytes, vstore, vl);

            int32_t last_min_buf[vl];
            __riscv_vse32_v_i32m1(last_min_buf, vpmin, vl);
            segment_min = last_min_buf[vl - 1];

            idx += (int)vl * gap;
            step += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t partial[1];
        __riscv_vse64_v_i64m1(partial, vred, 1);
        score += (long long)partial[0];
    }

    return score;
}

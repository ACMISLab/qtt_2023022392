/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4972
 * Dataset record id: teacher::codenet_c2c599c9385e7848_variant_a::grounded_direct_v1
 * sample_id: codenet_c2c599c9385e7848_variant_a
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
int filter_stride_reduce(const int *array, int length, int pivot, int stride,
                         int *filtered, int filtered_capacity,
                         long long *filtered_sum, int *longest_streak)
{
    if (!array || length < 0 || stride <= 0 || filtered_capacity < 0 ||
        (!filtered && filtered_capacity > 0)) {
        return -1;
    }

    int write_idx = 0;
    int streak = 0;
    int best_streak = 0;
    long long sum = 0;

    for (int i = 0; i < length; i += stride) {
        int value = *(array + i);
        if (value >= pivot) {
            if (write_idx < filtered_capacity) {
                *(filtered + write_idx) = value;
            }
            write_idx++;
            sum += value;
            streak++;
            if (streak > best_streak) {
                best_streak = streak;
            }
        } else {
            streak = 0;
        }
    }

    if (filtered_sum) {
        *filtered_sum = sum;
    }
    if (longest_streak) {
        *longest_streak = best_streak;
    }

    return write_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_reduce(const int *array, int length, int pivot, int stride, int *filtered, int filtered_capacity, long long *filtered_sum, int *longest_streak)
{
    if (!array || length < 0 || stride <= 0 || filtered_capacity < 0 ||
        (!filtered && filtered_capacity > 0)) {
        return -1;
    }

    int write_idx = 0;
    int streak = 0;
    int best_streak = 0;
    long long sum = 0;

    size_t count = 0;
    if (length > 0) {
        count = ((size_t)length + (size_t)stride - 1u) / (size_t)stride;
    }

    if (count != 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e32m1(count);
        __riscv_vsetvl_e64m2(vlmax);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        uint8_t mask_bits[(vlmax + 7u) / 8u];

        size_t idx = 0;
        while (idx < count) {
            size_t chunk = count - idx;
            if (chunk > vlmax) {
                chunk = vlmax;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

            const int *base = array + (ptrdiff_t)idx * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1_m(mactive, base, byte_stride, vlmax);

            vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(v, pivot, vlmax);
            vbool32_t msel = __riscv_vmand_mm_b32(mactive, mge, vlmax);

            __riscv_vsm_v_b32(mask_bits, msel, vlmax);
            for (size_t lane = 0; lane < chunk; ++lane) {
                if ((mask_bits[lane >> 3] >> (lane & 7u)) & 1u) {
                    streak++;
                    if (streak > best_streak) {
                        best_streak = streak;
                    }
                } else {
                    streak = 0;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            size_t nsel = __riscv_vcpop_m_b32(msel, vlmax);
            int dest = write_idx;
            write_idx += (int)nsel;

            if (filtered_capacity > 0 && dest < filtered_capacity && nsel != 0) {
                size_t store_n = nsel;
                size_t cap_rem = (size_t)(filtered_capacity - dest);
                if (store_n > cap_rem) {
                    store_n = cap_rem;
                }
                if (store_n != 0) {
                    vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(v, msel, vlmax);
                    __riscv_vse32_v_i32m1(filtered + dest, vcomp, store_n);
                }
            }

            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, v, msel, vlmax);

            __riscv_vsetvl_e64m2(vlmax);
            vint64m2_t vext = __riscv_vwadd_vx_i64m2(vsel, 0, vlmax);
            vsum = __riscv_vadd_vv_i64m2(vsum, vext, vlmax);

            idx += chunk;
        }

        __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero1, vlmax);
        sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    if (filtered_sum) {
        *filtered_sum = sum;
    }
    if (longest_streak) {
        *longest_streak = best_streak;
    }

    return write_idx;
}

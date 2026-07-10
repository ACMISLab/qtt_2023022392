/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2189
 * Dataset record id: teacher::codenet_4fb65f71171daeb9_variant_a::grounded_direct_v1
 * sample_id: codenet_4fb65f71171daeb9_variant_a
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
int strided_insertion_clamp(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0 || stride <= 0 || limit < 0) {
        return 0;
    }

    int moves = 0;
    for (int base = 0; base < stride && base < n; ++base) {
        for (int i = base + stride; i < n; i += stride) {
            int key = arr[i];
            int j = i - stride;
            while (j >= base && arr[j] > key) {
                arr[j + stride] = arr[j];
                j -= stride;
                ++moves;
            }
            arr[j + stride] = key;
        }
    }

    int violations = 0;
    long long weighted_sum = 0;
    for (int i = 0; i < n; ++i) {
        if (arr[i] < -limit) {
            arr[i] = -limit;
        } else if (arr[i] > limit) {
            arr[i] = limit;
        }

        if (i > 0 && arr[i - 1] > arr[i]) {
            ++violations;
        }
        weighted_sum += (long long)(i + 1) * arr[i];
    }

    return moves + violations + (int)(weighted_sum & 1LL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_insertion_clamp(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0 || stride <= 0 || limit < 0) {
        return 0;
    }

    int moves = 0;
    for (int base = 0; base < stride && base < n; ++base) {
        for (int i = base + stride; i < n; i += stride) {
            int key = arr[i];
            int j = i - stride;
            while (j >= base && arr[j] > key) {
                arr[j + stride] = arr[j];
                j -= stride;
                ++moves;
            }
            arr[j + stride] = key;
        }
    }

    int violations = 0;
    int parity = 0;

    int v0 = arr[0];
    int lo = -limit;
    if (v0 < lo) {
        v0 = lo;
    } else if (v0 > limit) {
        v0 = limit;
    }
    arr[0] = v0;
    parity = v0 & 1;
    int prev = v0;

    for (int i = 1; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(arr + i), vl);

        v = __riscv_vmax_vx_i32m8(v, lo, vl);
        v = __riscv_vmin_vx_i32m8(v, limit, vl);
        __riscv_vse32_v_i32m8((int32_t *)(arr + i), v, vl);

        vint32m8_t zero = __riscv_vmv_v_x_i32m8(0, vl);
        vuint32m8_t vid = __riscv_vid_v_u32m8(vl);

        vint32m8_t prevv = __riscv_vslideup_vx_i32m8(zero, v, 1, vl);
        vbool4_t m0 = __riscv_vmseq_vx_u32m8_b4(vid, 0, vl);
        prevv = __riscv_vmerge_vxm_i32m8(prevv, prev, m0, vl);

        vbool4_t mviol = __riscv_vmsgt_vv_i32m8_b4(prevv, v, vl);
        violations += (int)__riscv_vcpop_m_b4(mviol, vl);

        vuint32m8_t lane_par = __riscv_vand_vx_u32m8(vid, 1u, vl);
        vbool4_t meven = __riscv_vmseq_vx_u32m8_b4(lane_par, (uint32_t)(i & 1), vl);

        vint32m8_t lsb = __riscv_vand_vx_i32m8(v, 1, vl);
        vbool4_t modd = __riscv_vmsne_vx_i32m8_b4(lsb, 0, vl);
        vbool4_t modd_even = __riscv_vmand_mm_b4(meven, modd, vl);
        parity ^= (int)(__riscv_vcpop_m_b4(modd_even, vl) & 1u);

        vint32m8_t vlast = __riscv_vslidedown_vx_i32m8(v, vl - 1, vl);
        int32_t last = 0;
        __riscv_vse32_v_i32m8(&last, vlast, 1);
        prev = (int)last;

        i += (int)vl;
    }

    return moves + violations + parity;
}

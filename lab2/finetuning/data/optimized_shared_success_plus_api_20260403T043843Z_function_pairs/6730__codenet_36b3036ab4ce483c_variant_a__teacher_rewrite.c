/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6730
 * Dataset record id: teacher::codenet_36b3036ab4ce483c_variant_a::grounded_direct_v1
 * sample_id: codenet_36b3036ab4ce483c_variant_a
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
long long reorder_stride_successor(int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    long long gain = 0;

    for (int i = 0; i < n - 1; ++i) {
        int base = *(arr + i);
        int best = -1;

        for (int k = i + stride; k < n; k += stride) {
            int v = *(arr + k);
            if (v > base && (best < 0 || v < *(arr + best))) {
                best = k;
            }
        }

        if (best >= 0) {
            int tmp = *(arr + i);
            *(arr + i) = *(arr + best);
            *(arr + best) = tmp;
            gain += (long long)(*(arr + i) - *(arr + best));
        } else if (i + stride < n && *(arr + i + stride) < base) {
            *(arr + i + stride) += (base - *(arr + i + stride)) / 2;
            gain -= 1;
        }
    }

    long long reduction = 0;
    for (int p = 0; p < n; p += stride) {
        reduction += *(arr + p);
    }

    return gain + reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reorder_stride_successor(int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    long long gain = 0;
    const int sentinel = 2147483647;

    for (int i = 0; i < n - 1; ++i) {
        int base = arr[i];
        int best = -1;
        int best_val = 0;

        int start = i + stride;
        if (start < n) {
            int count = ((n - 1 - start) / stride) + 1;
            long byte_stride = (long)stride * (long)sizeof(int);
            int processed = 0;

            while (processed < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
                const int *base_ptr = arr + start + processed * stride;

                vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)base_ptr, byte_stride, vl);
                vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vv, base, vl);
                int old_best_val = best_val;

                if (best >= 0) {
                    vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vv, old_best_val, vl);
                    m = __riscv_vmand_mm_b32(m, mlt, vl);
                }

                vint32m1_t filtered = __riscv_vmerge_vxm_i32m1(vv, sentinel, m, vl);
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(sentinel, vl);
                vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(filtered, acc, vl);

                int32_t chunk_min = sentinel;
                __riscv_vse32_v_i32m1(&chunk_min, red, (size_t)1);

                if (chunk_min != sentinel) {
                    if (best < 0 || chunk_min < old_best_val) {
                        best_val = (int)chunk_min;
                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vv, best_val, vl);
                        vbool32_t msel = __riscv_vmand_mm_b32(m, meq, vl);
                        long lane = __riscv_vfirst_m_b32(msel, vl);
                        if (lane >= 0) {
                            best = start + (processed + (int)lane) * stride;
                        }
                    }
                }

                processed += (int)vl;
            }
        }

        if (best >= 0) {
            int tmp = arr[i];
            arr[i] = arr[best];
            arr[best] = tmp;
            gain += (long long)(arr[i] - arr[best]);
        } else if (i + stride < n && arr[i + stride] < base) {
            int t = arr[i + stride];
            arr[i + stride] = t + (base - t) / 2;
            gain -= 1;
        }
    }

    int rcount = (n - 1) / stride + 1;
    ptrdiff_t rbyte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vlacc = __riscv_vsetvl_e32m1((size_t)rcount);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlacc);
    for (int i = 0; i < rcount; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rcount - i));
        vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride),
                                               rbyte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vv, vl);
        i += (int)vl;
    }
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vwredsum_vs_i32m1_i64m1(vacc, vzero64, vlacc);
    long long reduction = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    return gain + reduction;
}

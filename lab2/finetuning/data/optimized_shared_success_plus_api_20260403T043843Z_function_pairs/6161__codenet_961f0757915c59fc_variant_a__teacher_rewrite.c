/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6161
 * Dataset record id: teacher::codenet_961f0757915c59fc_variant_a::whitelist_strict_v1
 * sample_id: codenet_961f0757915c59fc_variant_a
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
long long rebalance_stride_window(int *arr, int n, int stride, int threshold, int step)
{
    if (!arr || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (step <= 0) {
        step = 1;
    }

    int slow = 0;
    int fast = 0;
    while (fast + 2 * stride < n) {
        slow += stride;
        fast += 2 * stride;
    }

    long long left_sum = 0;
    long long right_sum = 0;
    int i = 0;

    while (i <= slow && i < n) {
        left_sum += (long long)*(arr + i);
        i += stride;
    }

    i = slow + stride;
    while (i < n) {
        right_sum += (long long)*(arr + i);
        i += stride;
    }

    int favor_left = (left_sum < right_sum);
    long long total_delta = 0;

    i = 0;
    while (i < n) {
        int old_v = *(arr + i);
        int new_v = old_v;

        if (i <= slow) {
            if (favor_left && old_v < threshold) {
                new_v = old_v + step;
            } else if (!favor_left && old_v > threshold + step) {
                new_v = old_v - step;
            }
        } else {
            if (!favor_left && old_v < threshold) {
                new_v = old_v + step;
            } else if (favor_left && old_v > threshold + step) {
                new_v = old_v - step;
            }
        }

        *(arr + i) = new_v;
        if (new_v >= old_v) {
            total_delta += (long long)(new_v - old_v);
        } else {
            total_delta += (long long)(old_v - new_v);
        }

        i += stride;
    }

    return total_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long rebalance_stride_window(int *arr, int n, int stride, int threshold, int step)
{
    if (!arr || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (step <= 0) {
        step = 1;
    }

    int slow = 0;
    int fast = 0;
    while (fast + 2 * stride < n) {
        slow += stride;
        fast += 2 * stride;
    }

    long long left_sum = 0;
    long long right_sum = 0;

    for (int i = 0; i <= slow && i < n; i += stride) {
        left_sum += (long long)arr[i];
    }
    for (int i = slow + stride; i < n; i += stride) {
        right_sum += (long long)arr[i];
    }

    const int favor_left = (left_sum < right_sum);
    const int thresh_plus = threshold + step;

    const int total_slots = (n + stride - 1) / stride;
    const int left_slots = slow / stride + 1;
    int right_slots = total_slots - left_slots;
    if (right_slots < 0) {
        right_slots = 0;
    }

    long long updates = 0;
    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (left_slots > 0) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)left_slots);
        const int vec_step = (int)vl;
        const int limit = left_slots - (left_slots % vec_step);

        const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t vacc = vzero_u32;

        for (int k = 0; k < limit; k += vec_step) {
            int *base = arr + k * stride;
            const vint32m1_t vold = (stride == 1)
                                       ? __riscv_vle32_v_i32m1((const int32_t *)base, vl)
                                       : __riscv_vlse32_v_i32m1((const int32_t *)base, stride_bytes, vl);

            vbool32_t m;
            vint32m1_t vupd;
            if (favor_left) {
                m = __riscv_vmslt_vx_i32m1_b32(vold, threshold, vl);
                vupd = __riscv_vadd_vx_i32m1(vold, step, vl);
            } else {
                m = __riscv_vmsgt_vx_i32m1_b32(vold, thresh_plus, vl);
                vupd = __riscv_vsub_vx_i32m1(vold, step, vl);
            }

            const vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vold, vupd, m, vl);
            if (stride == 1) {
                __riscv_vse32_v_i32m1((int32_t *)base, vnew, vl);
            } else {
                __riscv_vsse32_v_i32m1((int32_t *)base, stride_bytes, vnew, vl);
            }

            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, m, vl), vl);
        }

        const vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero_u32, vl);
        uint32_t chunk;
        __riscv_vse32_v_u32m1(&chunk, vsum, 1);
        updates += (long long)chunk;

        for (int k = limit; k < left_slots; ++k) {
            const int idx = k * stride;
            const int old_v = arr[idx];
            if (favor_left) {
                if (old_v < threshold) {
                    arr[idx] = old_v + step;
                    updates += 1;
                }
            } else {
                if (old_v > thresh_plus) {
                    arr[idx] = old_v - step;
                    updates += 1;
                }
            }
        }
    }

    if (right_slots > 0) {
        int *const right_base0 = arr + left_slots * stride;

        const size_t vl = __riscv_vsetvl_e32m1((size_t)right_slots);
        const int vec_step = (int)vl;
        const int limit = right_slots - (right_slots % vec_step);

        const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t vacc = vzero_u32;

        for (int k = 0; k < limit; k += vec_step) {
            int *base = right_base0 + k * stride;
            const vint32m1_t vold = (stride == 1)
                                       ? __riscv_vle32_v_i32m1((const int32_t *)base, vl)
                                       : __riscv_vlse32_v_i32m1((const int32_t *)base, stride_bytes, vl);

            vbool32_t m;
            vint32m1_t vupd;
            if (!favor_left) {
                m = __riscv_vmslt_vx_i32m1_b32(vold, threshold, vl);
                vupd = __riscv_vadd_vx_i32m1(vold, step, vl);
            } else {
                m = __riscv_vmsgt_vx_i32m1_b32(vold, thresh_plus, vl);
                vupd = __riscv_vsub_vx_i32m1(vold, step, vl);
            }

            const vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vold, vupd, m, vl);
            if (stride == 1) {
                __riscv_vse32_v_i32m1((int32_t *)base, vnew, vl);
            } else {
                __riscv_vsse32_v_i32m1((int32_t *)base, stride_bytes, vnew, vl);
            }

            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, m, vl), vl);
        }

        const vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero_u32, vl);
        uint32_t chunk;
        __riscv_vse32_v_u32m1(&chunk, vsum, 1);
        updates += (long long)chunk;

        for (int k = limit; k < right_slots; ++k) {
            const int idx = (left_slots + k) * stride;
            const int old_v = arr[idx];
            if (!favor_left) {
                if (old_v < threshold) {
                    arr[idx] = old_v + step;
                    updates += 1;
                }
            } else {
                if (old_v > thresh_plus) {
                    arr[idx] = old_v - step;
                    updates += 1;
                }
            }
        }
    }

    return updates * (long long)step;
}

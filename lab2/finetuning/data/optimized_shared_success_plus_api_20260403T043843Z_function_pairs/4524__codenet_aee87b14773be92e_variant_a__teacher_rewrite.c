/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4524
 * Dataset record id: teacher::codenet_aee87b14773be92e_variant_a::grounded_direct_v1
 * sample_id: codenet_aee87b14773be92e_variant_a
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
int find_stride_monotone_partition(const int *data, int n, int window, int max_stride, int threshold, int *best_gap) {
    int found = 0;
    int current_best = (best_gap != 0) ? *best_gap : -2147483647;

    if (data == 0 || n <= 0 || window < 2 || window > 64 || max_stride < 1) {
        return 0;
    }

    for (int stride = 1; stride <= max_stride; ++stride) {
        int span = (window - 1) * stride + 1;
        if (span > n) {
            continue;
        }

        for (int start = 0; start + span <= n; ++start) {
            int lower[64];
            int upper[64];
            int lower_count = 0;
            int upper_count = 0;
            int lower_sum = 0;
            int upper_sum = 0;
            const int *base = data + start;

            for (int k = 0; k < window; ++k) {
                int v = *(base + k * stride);
                if (v <= threshold) {
                    lower[lower_count++] = v;
                    lower_sum += v;
                } else {
                    upper[upper_count++] = v;
                    upper_sum += v;
                }
            }

            int ordered = 1;
            for (int i = 1; i < lower_count; ++i) {
                if (lower[i] < lower[i - 1]) {
                    ordered = 0;
                    break;
                }
            }

            if (ordered) {
                for (int i = 1; i < upper_count; ++i) {
                    if (upper[i] < upper[i - 1]) {
                        ordered = 0;
                        break;
                    }
                }
            }

            if (ordered) {
                int gap = upper_sum - lower_sum;
                if (!found || gap > current_best) {
                    current_best = gap;
                }
                found = 1;
            }
        }
    }

    if (best_gap != 0 && found) {
        *best_gap = current_best;
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_stride_monotone_partition(const int *data, int n, int window, int max_stride, int threshold, int *best_gap)
{
    int found = 0;
    int current_best = (best_gap != 0) ? *best_gap : -2147483647;

    if (data == 0 || n <= 0 || window < 2 || window > 64 || max_stride < 1) {
        return 0;
    }

    for (int stride = 1; stride <= max_stride; ++stride) {
        int span = (window - 1) * stride + 1;
        if (span > n) {
            continue;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        for (int start = 0; start + span <= n; ++start) {
            int lower[64];
            int upper[64];
            int lower_count = 0;
            int upper_count = 0;
            const int *base = data + start;

            for (int k = 0; k < window; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(window - k));
                vint32m1_t vs = __riscv_vlse32_v_i32m1(base + k * stride, byte_stride, vl);
                vbool32_t mlow = __riscv_vmsle_vx_i32m1_b32(vs, threshold, vl);
                size_t nlow = __riscv_vcpop_m_b32(mlow, vl);
                size_t nhigh = vl - nlow;

                vint32m1_t vlow = __riscv_vcompress_vm_i32m1(vs, mlow, vl);
                if (nlow) {
                    __riscv_vse32_v_i32m1(lower + lower_count, vlow, nlow);
                    lower_count += (int)nlow;
                }

                if (nhigh) {
                    vbool32_t mhigh = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
                    vint32m1_t vhigh = __riscv_vcompress_vm_i32m1(vs, mhigh, vl);
                    __riscv_vse32_v_i32m1(upper + upper_count, vhigh, nhigh);
                    upper_count += (int)nhigh;
                }

                k += (int)vl;
            }

            int ordered = 1;
            for (int idx = 1; idx < lower_count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(lower_count - idx));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(lower + idx, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(lower + idx - 1, vl);
                vbool32_t mviol = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
                if (__riscv_vfirst_m_b32(mviol, vl) >= 0) {
                    ordered = 0;
                    break;
                }
                idx += (int)vl;
            }

            if (ordered) {
                for (int idx = 1; idx < upper_count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(upper_count - idx));
                    vint32m1_t vcur = __riscv_vle32_v_i32m1(upper + idx, vl);
                    vint32m1_t vprev = __riscv_vle32_v_i32m1(upper + idx - 1, vl);
                    vbool32_t mviol = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
                    if (__riscv_vfirst_m_b32(mviol, vl) >= 0) {
                        ordered = 0;
                        break;
                    }
                    idx += (int)vl;
                }
            }

            if (ordered) {
                int lower_sum = 0;
                if (lower_count > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)lower_count);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vacc = vzero;
                    int idx = 0;
                    for (; idx + (int)vl <= lower_count; idx += (int)vl) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(lower + idx, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    }
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                    lower_sum = __riscv_vmv_x_s_i32m1_i32(vred);
                    for (; idx < lower_count; ++idx) {
                        lower_sum += lower[idx];
                    }
                }

                int upper_sum = 0;
                if (upper_count > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)upper_count);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vacc = vzero;
                    int idx = 0;
                    for (; idx + (int)vl <= upper_count; idx += (int)vl) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(upper + idx, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    }
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                    upper_sum = __riscv_vmv_x_s_i32m1_i32(vred);
                    for (; idx < upper_count; ++idx) {
                        upper_sum += upper[idx];
                    }
                }

                int gap = upper_sum - lower_sum;
                if (!found || gap > current_best) {
                    current_best = gap;
                }
                found = 1;
            }
        }
    }

    if (best_gap != 0 && found) {
        *best_gap = current_best;
    }

    return found;
}

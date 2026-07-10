/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3905
 * Dataset record id: teacher::codenet_954242f181159d06_variant_a::grounded_direct_v1
 * sample_id: codenet_954242f181159d06_variant_a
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
int count_strided_quad_matches(const int *data, int n, int stride, int target, int *state)
{
    if (data == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int hit_count = 0;
    for (int base = 0; base < n; ++base) {
        int found = 0;
        int best_gap = 0x7fffffff;

        for (int i = base; i < n; i += stride) {
            for (int j = i + stride; j < n; j += stride) {
                for (int k = j + stride; k < n; k += stride) {
                    for (int t = k + stride; t < n; t += stride) {
                        int sum = data[i] + data[j] + data[k] + data[t];
                        int gap = sum - target;
                        if (gap < 0) {
                            gap = -gap;
                        }
                        if (gap < best_gap) {
                            best_gap = gap;
                        }
                        if (sum == target) {
                            found = 1;
                            break;
                        }
                    }
                    if (found) {
                        break;
                    }
                }
                if (found) {
                    break;
                }
            }
            if (found) {
                break;
            }
        }

        if (found) {
            state[base] += 1;
            hit_count += 1;
        } else if (best_gap < state[base]) {
            state[base] = best_gap;
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_matches(const int *data, int n, int stride, int target, int *state)
{
    if (data == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int hit_count = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int base = 0; base < n; ++base) {
        int found = 0;
        int best_gap = 0x7fffffff;

        for (int i = base; i < n && !found; i += stride) {
            for (int j = i + stride; j < n && !found; j += stride) {
                for (int k = j + stride; k < n && !found; k += stride) {
                    int t_start = k + stride;
                    if (t_start >= n) {
                        continue;
                    }

                    int base3 = data[i] + data[j] + data[k];
                    int count_t = (n - t_start + stride - 1) / stride;
                    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count_t);
                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

                    for (int processed = 0; processed < count_t; processed += (int)vlmax) {
                        const int rem = count_t - processed;
                        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                        const int *tp = data + t_start + processed * stride;

                        const vint32m1_t vt = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)tp, byte_stride, vlmax);
                        const vint32m1_t vsum = __riscv_vadd_vx_i32m1(vt, base3, vlmax);
                        const vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsum, target, vlmax);

                        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vlmax);
                        const vuint32m1_t udiff = __riscv_vreinterpret_v_i32m1_u32m1(vdiff);
                        const vuint32m1_t udiff_neg = __riscv_vrsub_vx_u32m1(udiff, 0, vlmax);
                        const vuint32m1_t uabs = __riscv_vmerge_vvm_u32m1(udiff, udiff_neg, mneg, vlmax);
                        const vint32m1_t vabs = __riscv_vreinterpret_v_u32m1_i32m1(uabs);

                        vmin = __riscv_vmin_vv_i32m1_m(m, vmin, vabs, vlmax);
                    }

                    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
                    const vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
                    const int triple_gap = __riscv_vmv_x_s_i32m1_i32(vred);
                    if (triple_gap < best_gap) {
                        best_gap = triple_gap;
                        if (best_gap == 0) {
                            found = 1;
                        }
                    }
                }
            }
        }

        if (found) {
            state[base] += 1;
            hit_count += 1;
        } else if (best_gap < state[base]) {
            state[base] = best_gap;
        }
    }

    return hit_count;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2426
 * Dataset record id: teacher::codenet_5800a000fcc83539_variant_a::grounded_direct_v1
 * sample_id: codenet_5800a000fcc83539_variant_a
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
int count_strided_k_sum(const int *arr, int n, int stride, int k, int target, int *dp_buffer) {
    if (!arr || !dp_buffer || n <= 0 || stride <= 0 || k <= 0 || target <= 0) return 0;

    int positive_slots = 0;
    int max_value = 0;
    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v > 0) {
            positive_slots++;
            if (v > max_value) max_value = v;
        }
    }

    if (positive_slots < k) return 0;
    if (max_value == 0 || (long long)target > (long long)k * (long long)max_value) return 0;

    int width = target + 1;
    for (int j = 0; j <= k; ++j) {
        int *row = dp_buffer + j * width;
        for (int s = 0; s <= target; ++s) {
            row[s] = 0;
        }
    }
    dp_buffer[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v <= 0 || v > target) continue;

        for (int j = k; j >= 1; --j) {
            int *cur = dp_buffer + j * width;
            int *prev = dp_buffer + (j - 1) * width;
            for (int s = target; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    if (cur[s] > 1000000000 - add) {
                        cur[s] = 1000000000;
                    } else {
                        cur[s] += add;
                    }
                }
            }
        }
    }

    return dp_buffer[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum(const int *arr, int n, int stride, int k, int target, int *dp_buffer)
{
    if (!arr || !dp_buffer || n <= 0 || stride <= 0 || k <= 0 || target <= 0) return 0;

    int positive_slots = 0;
    int max_value = 0;

    int steps = (n + stride - 1) / stride;
    if (steps <= 0) return 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    ptrdiff_t arr_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int t = 0; t < steps;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - t));

        vint32m1_t vs =
            __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)t * (ptrdiff_t)stride, arr_byte_stride, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);

        vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzeros, vones, mpos, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);

        vint32m1_t vpos = __riscv_vmax_vx_i32m1(vs, 0, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vpos, vl);

        t += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    vint32m1_t vredmax = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vlmax);
    __riscv_vse32_v_i32m1((int32_t *)&positive_slots, vsum, 1);
    __riscv_vse32_v_i32m1((int32_t *)&max_value, vredmax, 1);

    if (positive_slots < k) return 0;
    if (max_value == 0 || (long long)target > (long long)k * (long long)max_value) return 0;

    int width = target + 1;
    for (int j = 0; j <= k; ++j) {
        int *row = dp_buffer + j * width;
        for (int s = 0; s < width; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - s));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + s, vz, vl);
            s += (int)vl;
        }
    }
    dp_buffer[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v <= 0 || v > target) continue;

        for (int j = k; j >= 1; --j) {
            int *cur = dp_buffer + j * width;
            int *prev = dp_buffer + (j - 1) * width;

            for (int s = v; s <= target;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s + 1));

                vint32m1_t vadd = __riscv_vle32_v_i32m1((const int32_t *)(prev + (s - v)), vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(cur + s), vl);
                vint32m1_t vres = __riscv_vadd_vv_i32m1(vcur, vadd, vl);

                vbool32_t msat = __riscv_vmsgt_vx_i32m1_b32(vres, 1000000000, vl);
                vint32m1_t vcap = __riscv_vmv_v_x_i32m1(1000000000, vl);
                vres = __riscv_vmerge_vvm_i32m1(vres, vcap, msat, vl);

                __riscv_vse32_v_i32m1((int32_t *)(cur + s), vres, vl);
                s += (int)vl;
            }
        }
    }

    return dp_buffer[k * width + target];
}

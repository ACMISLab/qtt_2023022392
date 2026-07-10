/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5197
 * Dataset record id: teacher::codenet_ce13505b5bab9354_variant_a::grounded_direct_v1
 * sample_id: codenet_ce13505b5bab9354_variant_a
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
int count_strided_triples_under_target(const int *data, int n, int stride, int target, int *best_sum_out)
{
    if (data == 0 || best_sum_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = 0;
    int best = 0;
    int has_best = 0;

    for (int i = 0; i < n; i += stride) {
        int first = *(data + i);
        for (int j = i + stride; j < n; j += stride) {
            int pair_sum = first + *(data + j);
            if (pair_sum > target) {
                continue;
            }
            for (int k = j + stride; k < n; k += stride) {
                int total = pair_sum + *(data + k);
                if (total <= target) {
                    ++count;
                    if (!has_best || total > best) {
                        best = total;
                        has_best = 1;
                    }
                }
            }
        }
    }

    *best_sum_out = has_best ? best : 0;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_triples_under_target(const int *data, int n, int stride, int target, int *best_sum_out)
{
    if (data == 0 || best_sum_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = 0;
    int best = 0;
    int has_best = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int first = data[i];
        for (int j = i + stride; j < n; j += stride) {
            int pair_sum = first + data[j];
            if (pair_sum > target) {
                continue;
            }

            int k = j + stride;
            int remaining = (n - k + stride - 1) / stride;
            if (remaining > 0) {
                size_t vl_acc = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t vmin = __riscv_vmv_v_x_i32m1(INT32_MIN, vl_acc);
                vint32m1_t vcnt = vzero;
                vint32m1_t vmaxv = vmin;

                int kk = k;
                int rem = remaining;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t vk = __riscv_vlse32_v_i32m1((const int32_t *)(data + kk), byte_stride, vl);
                    vint32m1_t vt = __riscv_vadd_vx_i32m1(vk, pair_sum, vl);

                    vbool32_t m = __riscv_vmsle_vx_i32m1_b32(vt, target, vl);
                    vint32m1_t ones = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, ones, vl);

                    vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vmin, vt, m, vl);
                    vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vcand, vl);

                    kk += (int)vl * stride;
                    rem -= (int)vl;
                }

                __riscv_vsetvl_e32m1(vl_acc);
                vint32m1_t cnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl_acc);
                int32_t cnt_add = 0;
                __riscv_vse32_v_i32m1(&cnt_add, cnt_red, 1);
                if (cnt_add != 0) {
                    count += (int)cnt_add;
                    vint32m1_t best_red = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vmin, vl_acc);
                    int32_t best_add = INT32_MIN;
                    __riscv_vse32_v_i32m1(&best_add, best_red, 1);
                    if (!has_best || best_add > best) {
                        best = (int)best_add;
                        has_best = 1;
                    }
                }
            }
        }
    }

    *best_sum_out = has_best ? best : 0;
    return count;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6257
 * Dataset record id: teacher::codenet_ccbdf3e00ab1669a_variant_a::whitelist_strict_v1
 * sample_id: codenet_ccbdf3e00ab1669a_variant_a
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
int stride_group_rank_and_reduce(int *arr, int n, int stride, int bias, long long *reduction) {
    if (arr == 0 || reduction == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int moves = 0;
    long long sum = 0;

    for (int group = 0; group < stride; ++group) {
        for (int i = group + stride; i < n; i += stride) {
            int key = arr[i];
            int j = i - stride;

            while (j >= group && arr[j] < key) {
                arr[j + stride] = arr[j];
                j -= stride;
                moves++;
            }
            arr[j + stride] = key;
        }

        for (int i = group; i < n; i += stride) {
            if (arr[i] > bias) {
                arr[i] -= bias;
            } else if (arr[i] < -bias) {
                arr[i] += bias;
            }
            sum += arr[i];
        }
    }

    *reduction = sum;
    return moves;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_group_rank_and_reduce(int *arr, int n, int stride, int bias, long long *reduction)
{
    if (arr == 0 || reduction == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int moves = 0;

    for (int group = 0; group < stride; ++group) {
        for (int i = group + stride; i < n; i += stride) {
            int key = arr[i];
            int j = i - stride;

            while (j >= group && arr[j] < key) {
                arr[j + stride] = arr[j];
                j -= stride;
                moves++;
            }
            arr[j + stride] = key;
        }
    }

    const int neg_bias = -bias;
    size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)n);
    size_t vlmax64 = __riscv_vsetvl_e64m2(vlmax32);
    vint64m2_t v_sum = __riscv_vmv_v_x_i64m2(0, vlmax64);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t v_minus = __riscv_vsub_vx_i32m1(v, bias, vl);
        vint32m1_t v_plus = __riscv_vadd_vx_i32m1(v, bias, vl);

        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v, bias, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v, neg_bias, vl);
        m_lo = __riscv_vmand_mm_b32(m_lo, __riscv_vmnot_m_b32(m_hi, vl), vl);

        vint32m1_t v_adj = __riscv_vmerge_vvm_i32m1(v, v_minus, m_hi, vl);
        v_adj = __riscv_vmerge_vvm_i32m1(v_adj, v_plus, m_lo, vl);

        __riscv_vse32_v_i32m1((int32_t *)(arr + i), v_adj, vl);

        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v_adj, vl);
        v_sum = __riscv_vadd_vv_i64m2(v_sum, v64, vl);
        i += (int)vl;
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_red = __riscv_vredsum_vs_i64m2_i64m1(v_sum, v0, vlmax64);
    int64_t sum_lane = 0;
    __riscv_vse64_v_i64m1(&sum_lane, v_red, 1);
    *reduction = (long long)sum_lane;
    return moves;
}

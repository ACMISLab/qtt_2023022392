/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6531
 * Dataset record id: teacher::codenet_1d4e669293963599_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d4e669293963599_variant_a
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
int count_strided_pairs_with_sum(const int *values, int n, int stride, int target) {
    int freq[19];
    int pair_count = 0;

    if (values == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < 19; ++i) {
        freq[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int v = *(values + i);
        if (v >= 0 && v <= 18) {
            freq[v] += 1;
        }
    }

    for (int k = 0; k <= 18; ++k) {
        int l = target - k;
        if (l >= 0 && l <= 18) {
            if (k < l) {
                pair_count += freq[k] * freq[l];
            } else if (k == l) {
                pair_count += (freq[k] * (freq[k] - 1)) / 2;
            }
        }
    }

    return pair_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_pairs_with_sum(const int *values, int n, int stride, int target)
{
    int freq[19] = {0};
    int pair_count = 0;

    if (values == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t acc0 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc1 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc2 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc3 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc4 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc5 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc6 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc7 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc8 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc9 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc10 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc11 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc12 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc13 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc14 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc15 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc16 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc17 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc18 = __riscv_vmv_v_x_u32m1(0, vl);

    const int *p = values;
    int i = 0;
    for (; i + (int)vl <= count; i += (int)vl) {
        const vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);

        acc0 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 0, vl), acc0, 1u, vl);
        acc1 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vl), acc1, 1u, vl);
        acc2 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 2, vl), acc2, 1u, vl);
        acc3 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 3, vl), acc3, 1u, vl);
        acc4 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 4, vl), acc4, 1u, vl);
        acc5 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 5, vl), acc5, 1u, vl);
        acc6 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 6, vl), acc6, 1u, vl);
        acc7 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 7, vl), acc7, 1u, vl);
        acc8 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 8, vl), acc8, 1u, vl);
        acc9 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 9, vl), acc9, 1u, vl);
        acc10 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 10, vl), acc10, 1u, vl);
        acc11 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 11, vl), acc11, 1u, vl);
        acc12 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 12, vl), acc12, 1u, vl);
        acc13 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 13, vl), acc13, 1u, vl);
        acc14 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 14, vl), acc14, 1u, vl);
        acc15 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 15, vl), acc15, 1u, vl);
        acc16 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 16, vl), acc16, 1u, vl);
        acc17 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 17, vl), acc17, 1u, vl);
        acc18 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 18, vl), acc18, 1u, vl);

        p += (ptrdiff_t)vl * (ptrdiff_t)stride;
    }

    const vuint32m1_t v_zero = __riscv_vmv_v_x_u32m1(0, vl);
    freq[0] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc0, v_zero, vl));
    freq[1] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc1, v_zero, vl));
    freq[2] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc2, v_zero, vl));
    freq[3] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc3, v_zero, vl));
    freq[4] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc4, v_zero, vl));
    freq[5] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc5, v_zero, vl));
    freq[6] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc6, v_zero, vl));
    freq[7] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc7, v_zero, vl));
    freq[8] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc8, v_zero, vl));
    freq[9] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc9, v_zero, vl));
    freq[10] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc10, v_zero, vl));
    freq[11] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc11, v_zero, vl));
    freq[12] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc12, v_zero, vl));
    freq[13] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc13, v_zero, vl));
    freq[14] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc14, v_zero, vl));
    freq[15] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc15, v_zero, vl));
    freq[16] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc16, v_zero, vl));
    freq[17] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc17, v_zero, vl));
    freq[18] += (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc18, v_zero, vl));

    for (; i < count; ++i, p += stride) {
        int v = *p;
        if (v >= 0 && v <= 18) {
            freq[v] += 1;
        }
    }

    for (int k = 0; k <= 18; ++k) {
        int l = target - k;
        if (l >= 0 && l <= 18) {
            if (k < l) {
                pair_count += freq[k] * freq[l];
            } else if (k == l) {
                pair_count += (freq[k] * (freq[k] - 1)) / 2;
            }
        }
    }

    return pair_count;
}

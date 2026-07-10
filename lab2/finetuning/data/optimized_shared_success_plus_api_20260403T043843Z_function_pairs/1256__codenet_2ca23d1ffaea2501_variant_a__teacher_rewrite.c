/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1256
 * Dataset record id: teacher::codenet_2ca23d1ffaea2501_variant_a::grounded_direct_v1
 * sample_id: codenet_2ca23d1ffaea2501_variant_a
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
int filter_stride_peaks(const int *input, int n, int gap, int threshold, int *mask, long long *sum_out) {
    if (input == 0 || mask == 0 || sum_out == 0 || n <= 0 || gap <= 0) {
        return -1;
    }

    int i = 0;
    while (i < n) {
        mask[i] = 1;
        i++;
    }

    i = 0;
    while (i < n) {
        if (mask[i] == 1 && input[i] >= threshold) {
            int k = 1;
            int max_k = (n - 1 - i) / gap;
            while (k <= max_k) {
                int idx = i + k * gap;
                if (input[idx] <= input[i]) {
                    mask[idx] = 0;
                } else {
                    mask[i] = 0;
                    break;
                }
                k++;
            }
        }
        i++;
    }

    long long total = 0;
    int kept = 0;
    i = 0;
    while (i < n) {
        if (mask[i] == 1) {
            total += input[i];
            kept++;
        }
        i++;
    }

    *sum_out = total;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_peaks(const int *input, int n, int gap, int threshold, int *mask, long long *sum_out)
{
    if (input == 0 || mask == 0 || sum_out == 0 || n <= 0 || gap <= 0) {
        return -1;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mask + i, vone, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < n) {
        if (mask[i] == 1 && input[i] >= threshold) {
            int base = input[i];
            int k = 1;
            int max_k = (n - 1 - i) / gap;
            while (k <= max_k) {
                int idx = i + k * gap;
                if (input[idx] <= base) {
                    mask[idx] = 0;
                } else {
                    mask[i] = 0;
                    break;
                }
                k++;
            }
        }
        i++;
    }

    long long total = 0;
    int kept = 0;
    i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vkept_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vmask = __riscv_vle32_v_i32m1((const int32_t *)(mask + i), vl);
        vbool32_t mkeep = __riscv_vmseq_vx_i32m1_b32(vmask, 1, vl);

        vint32m1_t v01 = __riscv_vmv_v_x_i32m1(0, vl);
        v01 = __riscv_vmerge_vxm_i32m1(v01, 1, mkeep, vl);
        vkept_acc = __riscv_vadd_vv_i32m1(vkept_acc, v01, vl);

        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        vint32m1_t vsel32 = __riscv_vmul_vv_i32m1(vin, v01, vl);
        vint64m2_t vsel64 = __riscv_vwadd_vx_i64m2(vsel32, 0, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vsel64, vl);

        i += (int)vl;
    }

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vkept = __riscv_vredsum_vs_i32m1_i32m1(vkept_acc, vzero32, vlmax);
    kept = (int)__riscv_vmv_x_s_i32m1_i32(vkept);

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64, vlmax);
    total = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    *sum_out = total;
    return kept;
}

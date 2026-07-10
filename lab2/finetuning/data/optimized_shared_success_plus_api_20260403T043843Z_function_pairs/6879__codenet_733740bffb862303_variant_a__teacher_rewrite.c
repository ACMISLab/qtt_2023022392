/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6879
 * Dataset record id: teacher::codenet_733740bffb862303_variant_a::grounded_direct_v1
 * sample_id: codenet_733740bffb862303_variant_a
 * split: val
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
int count_strided_triplet_bins(const int *arr, int n, int stride, int *bins, int bin_count)
{
    int total = 0;
    int i, j, k;

    if (arr == 0 || bins == 0 || n <= 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < bin_count; ++i) {
        bins[i] = 0;
    }

    for (i = 0; i < n; i += stride) {
        int ai = *(arr + i);
        for (j = i + stride; j < n; j += stride) {
            int aij = ai + *(arr + j);
            for (k = j + stride; k < n; k += stride) {
                int s = aij + *(arr + k);
                if (s >= 0 && s < bin_count) {
                    bins[s] += 1;
                    total += 1;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_triplet_bins(const int *arr, int n, int stride, int *bins, int bin_count)
{
    int total = 0;
    int i, j;

    if (arr == 0 || bins == 0 || n <= 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < bin_count; ++i) {
        bins[i] = 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (i = 0; i < n; i += stride) {
        int ai = arr[i];
        for (j = i + stride; j < n; j += stride) {
            int aij = ai + arr[j];
            int k_start = j + stride;
            if (k_start >= n) {
                continue;
            }

            int remaining = (n - k_start + stride - 1) / stride;
            if (bin_count > 0 && bin_count <= 16) {
                size_t vl_acc = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc1 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc2 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc3 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc4 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc5 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc6 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc7 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc8 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc9 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc10 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc11 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc12 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc13 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc14 = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t acc15 = __riscv_vmv_v_x_i32m1(0, vl_acc);

                int k_index = k_start;
                int rem = remaining;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t vk = __riscv_vlse32_v_i32m1((const int32_t *)(arr + k_index), byte_stride, vl);
                    vint32m1_t vs = __riscv_vadd_vx_i32m1(vk, aij, vl);

                    if (bin_count > 0) acc0 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 0, vl), acc0, 1, vl);
                    if (bin_count > 1) acc1 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 1, vl), acc1, 1, vl);
                    if (bin_count > 2) acc2 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 2, vl), acc2, 1, vl);
                    if (bin_count > 3) acc3 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 3, vl), acc3, 1, vl);
                    if (bin_count > 4) acc4 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 4, vl), acc4, 1, vl);
                    if (bin_count > 5) acc5 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 5, vl), acc5, 1, vl);
                    if (bin_count > 6) acc6 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 6, vl), acc6, 1, vl);
                    if (bin_count > 7) acc7 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 7, vl), acc7, 1, vl);
                    if (bin_count > 8) acc8 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 8, vl), acc8, 1, vl);
                    if (bin_count > 9) acc9 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 9, vl), acc9, 1, vl);
                    if (bin_count > 10) acc10 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 10, vl), acc10, 1, vl);
                    if (bin_count > 11) acc11 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 11, vl), acc11, 1, vl);
                    if (bin_count > 12) acc12 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 12, vl), acc12, 1, vl);
                    if (bin_count > 13) acc13 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 13, vl), acc13, 1, vl);
                    if (bin_count > 14) acc14 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 14, vl), acc14, 1, vl);
                    if (bin_count > 15) acc15 = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vs, 15, vl), acc15, 1, vl);

                    k_index += (int)vl * stride;
                    rem -= (int)vl;
                }

                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl_acc);
                if (bin_count > 0) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc0, z, vl_acc));
                    bins[0] += cnt;
                    total += cnt;
                }
                if (bin_count > 1) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc1, z, vl_acc));
                    bins[1] += cnt;
                    total += cnt;
                }
                if (bin_count > 2) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc2, z, vl_acc));
                    bins[2] += cnt;
                    total += cnt;
                }
                if (bin_count > 3) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc3, z, vl_acc));
                    bins[3] += cnt;
                    total += cnt;
                }
                if (bin_count > 4) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc4, z, vl_acc));
                    bins[4] += cnt;
                    total += cnt;
                }
                if (bin_count > 5) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc5, z, vl_acc));
                    bins[5] += cnt;
                    total += cnt;
                }
                if (bin_count > 6) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc6, z, vl_acc));
                    bins[6] += cnt;
                    total += cnt;
                }
                if (bin_count > 7) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc7, z, vl_acc));
                    bins[7] += cnt;
                    total += cnt;
                }
                if (bin_count > 8) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc8, z, vl_acc));
                    bins[8] += cnt;
                    total += cnt;
                }
                if (bin_count > 9) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc9, z, vl_acc));
                    bins[9] += cnt;
                    total += cnt;
                }
                if (bin_count > 10) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc10, z, vl_acc));
                    bins[10] += cnt;
                    total += cnt;
                }
                if (bin_count > 11) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc11, z, vl_acc));
                    bins[11] += cnt;
                    total += cnt;
                }
                if (bin_count > 12) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc12, z, vl_acc));
                    bins[12] += cnt;
                    total += cnt;
                }
                if (bin_count > 13) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc13, z, vl_acc));
                    bins[13] += cnt;
                    total += cnt;
                }
                if (bin_count > 14) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc14, z, vl_acc));
                    bins[14] += cnt;
                    total += cnt;
                }
                if (bin_count > 15) {
                    int cnt = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc15, z, vl_acc));
                    bins[15] += cnt;
                    total += cnt;
                }
            } else {
                for (int k = k_start; k < n; k += stride) {
                    int s = aij + arr[k];
                    if (s >= 0 && s < bin_count) {
                        bins[s] += 1;
                        total += 1;
                    }
                }
            }
        }
    }

    return total;
}

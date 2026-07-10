/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4356
 * Dataset record id: teacher::codenet_a77427cb350381ac_variant_a::grounded_direct_v1
 * sample_id: codenet_a77427cb350381ac_variant_a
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
long long process_blocks_without_zero(int *arr, int n, int block_len, int stride, int cap) {
    if (!arr || n <= 0 || block_len <= 0 || stride <= 0 || cap < 0) {
        return 0;
    }

    long long total = 0;

    for (int i = 0; i < n; i += block_len) {
        int has_zero = 0;
        int end = i + block_len;
        if (end > n) {
            end = n;
        }

        for (int j = i; j < end; ++j) {
            if (arr[j] == 0) {
                has_zero = 1;
                break;
            }
        }

        if (!has_zero) {
            long long local_sum = 0;
            for (int j = 0; j < block_len; ++j) {
                int idx = i + j * stride;
                if (idx >= n) {
                    break;
                }

                int v = arr[idx];
                if (v > cap) {
                    v = cap;
                    arr[idx] = v;
                } else if (v < -cap) {
                    v = -cap;
                    arr[idx] = v;
                }

                local_sum += v;
            }
            total += local_sum;
        } else {
            for (int j = i; j < end; ++j) {
                if (arr[j] > 0) {
                    arr[j] -= 1;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long process_blocks_without_zero(int *arr, int n, int block_len, int stride, int cap)
{
    if (!arr || n <= 0 || block_len <= 0 || stride <= 0 || cap < 0) {
        return 0;
    }

    long long total = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += block_len) {
        int has_zero = 0;
        int end = i + block_len;
        if (end > n) {
            end = n;
        }

        for (int j = i; j < end; ++j) {
            if (arr[j] == 0) {
                has_zero = 1;
                break;
            }
        }

        if (!has_zero) {
            int max_j = block_len;
            if (i < n) {
                int reachable = (n - 1 - i) / stride + 1;
                if (reachable < max_j) {
                    max_j = reachable;
                }
            } else {
                max_j = 0;
            }

            if (max_j > 0) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)max_j);
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

                int j = 0;
                while (j < max_j) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(max_j - j));
                    int *base = arr + i + j * stride;

                    vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                    v = __riscv_vmin_vx_i32m1(v, cap, vl);
                    v = __riscv_vmax_vx_i32m1(v, -cap, vl);

                    __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);

                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);

                    j += (int)vl;
                }

                vint64m1_t red =
                    __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
                total += __riscv_vmv_x_s_i64m1_i64(red);
            }
        } else {
            for (int j = i; j < end; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(arr + j, vl);
                vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
                vint32m1_t vdec = __riscv_vsub_vx_i32m1(v, 1, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(v, vdec, pos, vl);
                __riscv_vse32_v_i32m1(arr + j, vout, vl);
                j += (int)vl;
            }
        }
    }

    return total;
}

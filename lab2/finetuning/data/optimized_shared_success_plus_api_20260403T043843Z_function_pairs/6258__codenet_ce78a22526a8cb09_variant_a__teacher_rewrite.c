/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6258
 * Dataset record id: teacher::codenet_ce78a22526a8cb09_variant_a::whitelist_strict_v1
 * sample_id: codenet_ce78a22526a8cb09_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int reduce_strided_peaks(const int *input, int n, int stride, int rounds, int radius, int *scratch) {
    if (input == 0 || scratch == 0 || n <= 0 || stride <= 0 || rounds <= 0) {
        return 0;
    }
    if (rounds > n) {
        rounds = n;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (int i = 0; i < n; ++i) {
        scratch[i] = input[i];
    }

    long long total = 0;
    for (int r = 0; r < rounds; ++r) {
        int best_idx = -1;
        int best_val = 0;

        for (int lane = 0; lane < stride; ++lane) {
            for (int i = lane; i < n; i += stride) {
                int v = scratch[i];
                if (v < 0) {
                    continue;
                }
                if (best_idx < 0 || v > best_val || (v == best_val && i < best_idx)) {
                    best_idx = i;
                    best_val = v;
                }
            }
        }

        if (best_idx < 0 || best_val <= 0) {
            break;
        }

        total += best_val;
        scratch[best_idx] = -1;

        int left = best_idx - radius;
        int right = best_idx + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        for (int i = left; i <= right; ++i) {
            if (scratch[i] > 0) {
                int d = i - best_idx;
                if (d < 0) {
                    d = -d;
                }
                scratch[i] -= (d + 1) / 2;
                if (scratch[i] < 0) {
                    scratch[i] = 0;
                }
            }
        }

        int lane = best_idx % stride;
        for (int i = lane; i < n; i += stride) {
            if (scratch[i] > 0) {
                scratch[i] -= 1;
            }
        }
    }

    if (total > 0x7fffffffLL) {
        return 0x7fffffff;
    }
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_peaks(const int *input, int n, int stride, int rounds, int radius, int *scratch)
{
    if (input == 0 || scratch == 0 || n <= 0 || stride <= 0 || rounds <= 0) {
        return 0;
    }
    if (rounds > n) {
        rounds = n;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(scratch + i), v, vl);
        i += (int)vl;
    }

    long long total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int32_t vmin_scalar = (int32_t)(-2147483647 - 1);
    const vint32m1_t vmin_seed = __riscv_vmv_v_x_i32m1(vmin_scalar, 1);

    for (int r = 0; r < rounds; ++r) {
        int best_idx = -1;
        int best_val = 0;

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(scratch + i), vl);

            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vmin = __riscv_vmv_v_x_i32m1(vmin_scalar, vl);
            vint32m1_t v_masked = __riscv_vmerge_vvm_i32m1(vmin, v, m_pos, vl);

            vint32m1_t v_max = __riscv_vredmax_vs_i32m1_i32m1(v_masked, vmin_seed, vl);
            int32_t block_max = vmin_scalar;
            __riscv_vse32_v_i32m1(&block_max, v_max, 1);

            if ((int)block_max > best_val) {
                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v_masked, block_max, vl);
                ptrdiff_t first = __riscv_vfirst_m_b32(m_eq, vl);
                best_val = (int)block_max;
                best_idx = i + (int)first;
            }

            i += (int)vl;
        }

        if (best_idx < 0 || best_val <= 0) {
            break;
        }

        total += (long long)best_val;
        scratch[best_idx] = -1;

        int left = best_idx - radius;
        int right = best_idx + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        for (int i = left; i <= right; ++i) {
            if (scratch[i] > 0) {
                int d = i - best_idx;
                if (d < 0) {
                    d = -d;
                }
                scratch[i] -= (d + 1) / 2;
                if (scratch[i] < 0) {
                    scratch[i] = 0;
                }
            }
        }

        int lane = best_idx % stride;
        if (lane < n) {
            int count = ((n - 1 - lane) / stride) + 1;
            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                int *base = scratch + lane + k * stride;
                vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
                vint32m1_t dec = __riscv_vsub_vx_i32m1(vs, 1, vl);
                vint32m1_t out = __riscv_vmerge_vvm_i32m1(vs, dec, m, vl);
                __riscv_vsse32_v_i32m1(base, byte_stride, out, vl);
                k += (int)vl;
            }
        }
    }

    if (total > 0x7fffffffLL) {
        return 0x7fffffff;
    }
    return (int)total;
}

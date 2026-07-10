/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1715
 * Dataset record id: teacher::codenet_3d2c9dda8c828b2a_variant_a::grounded_direct_v1
 * sample_id: codenet_3d2c9dda8c828b2a_variant_a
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
int count_strided_subset_permutations(const int *base, int logical_n, int stride, int pick, int target) {
    if (base == 0 || logical_n <= 0 || stride <= 0 || pick < 0 || pick > logical_n) {
        return 0;
    }

    int used[logical_n];
    int chosen[pick > 0 ? pick : 1];
    int next_index[pick + 1];
    int partial_sum[pick + 1];
    int total = 0;
    int depth = 0;

    for (int i = 0; i < logical_n; ++i) {
        used[i] = 0;
    }
    for (int d = 0; d <= pick; ++d) {
        next_index[d] = 0;
        partial_sum[d] = 0;
    }

    while (depth >= 0) {
        if (depth == pick) {
            if (partial_sum[depth] == target) {
                ++total;
            }
            --depth;
            if (depth >= 0) {
                used[chosen[depth]] = 0;
            }
            continue;
        }

        int moved = 0;
        for (int i = next_index[depth]; i < logical_n; ++i) {
            if (used[i]) {
                continue;
            }

            int value = *(base + i * stride);
            int sum2 = partial_sum[depth] + value;

            if (target >= 0 && value >= 0 && sum2 > target) {
                continue;
            }

            used[i] = 1;
            chosen[depth] = i;
            next_index[depth] = i + 1;
            partial_sum[depth + 1] = sum2;
            next_index[depth + 1] = 0;
            ++depth;
            moved = 1;
            break;
        }

        if (!moved) {
            next_index[depth] = 0;
            --depth;
            if (depth >= 0) {
                used[chosen[depth]] = 0;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_subset_permutations(const int *base, int logical_n, int stride, int pick, int target)
{
    if (base == 0 || logical_n <= 0 || stride <= 0 || pick < 0 || pick > logical_n) {
        return 0;
    }

    int used[logical_n];
    int chosen[pick > 0 ? pick : 1];
    int next_index[pick + 1];
    int partial_sum[pick + 1];
    int total = 0;
    int depth = 0;

    for (int i = 0; i < logical_n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(logical_n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(used + i, vz, vl);
        i += (int)vl;
    }
    for (int d = 0; d <= pick; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pick + 1 - d));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(next_index + d, vz, vl);
        __riscv_vse32_v_i32m1(partial_sum + d, vz, vl);
        d += (int)vl;
    }

    {
        long byte_stride = (long)stride * (long)sizeof(int);

        while (depth >= 0) {
            if (depth == pick) {
                if (partial_sum[depth] == target) {
                    ++total;
                }
                --depth;
                if (depth >= 0) {
                    used[chosen[depth]] = 0;
                }
                continue;
            }

            int moved = 0;
            int start = next_index[depth];
            int sum_base = partial_sum[depth];

            while (start < logical_n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(logical_n - start));
                vint32m1_t vvals = __riscv_vlse32_v_i32m1(base + (long)start * (long)stride, (ptrdiff_t)byte_stride, vl);
                vint32m1_t vused = __riscv_vle32_v_i32m1(used + start, vl);

                vbool32_t m_unused = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
                vbool32_t m_eligible = m_unused;
                if (target >= 0) {
                    vbool32_t m_val_nonneg = __riscv_vmsge_vx_i32m1_b32(vvals, 0, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vvals, sum_base, vl);
                    vbool32_t m_sum_gt = __riscv_vmsgt_vx_i32m1_b32(vsum, target, vl);
                    vbool32_t m_skip = __riscv_vmand_mm_b32(m_val_nonneg, m_sum_gt, vl);
                    m_eligible = __riscv_vmand_mm_b32(m_unused, __riscv_vmnot_m_b32(m_skip, vl), vl);
                }

                long first = __riscv_vfirst_m_b32(m_eligible, vl);
                if (first >= 0) {
                    int i = start + (int)first;
                    int value = *(base + (long)i * (long)stride);
                    int sum2 = sum_base + value;

                    used[i] = 1;
                    chosen[depth] = i;
                    next_index[depth] = i + 1;
                    partial_sum[depth + 1] = sum2;
                    next_index[depth + 1] = 0;
                    ++depth;
                    moved = 1;
                }

                if (moved) {
                    break;
                }
                start += (int)vl;
            }

            if (!moved) {
                next_index[depth] = 0;
                --depth;
                if (depth >= 0) {
                    used[chosen[depth]] = 0;
                }
            }
        }
    }

    return total;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6360
 * Dataset record id: teacher::codenet_762c021026b8e803_variant_a::skeleton_first_v1
 * sample_id: codenet_762c021026b8e803_variant_a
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
int build_digit_sum_frontier(
    int num,
    int max_depth,
    const int *seed_sums,
    int seed_count,
    int *frontier_a,
    int *frontier_b,
    int frontier_capacity,
    int *best_depth,
    int reduce_stride
) {
    if (num < 0 || max_depth < 0 || frontier_capacity <= 0 ||
        seed_sums == 0 || frontier_a == 0 || frontier_b == 0 || best_depth == 0) {
        return 0;
    }

    if (reduce_stride < 1) {
        reduce_stride = 1;
    }

    for (int i = 0; i <= num; ++i) {
        best_depth[i] = -1;
    }

    int frontier_count = 0;
    for (int i = 0; i < seed_count; ++i) {
        int s = seed_sums[i];
        if (s < 0 || s > num) {
            continue;
        }
        if (best_depth[s] == -1) {
            best_depth[s] = 0;
            if (frontier_count < frontier_capacity) {
                frontier_a[frontier_count] = s;
                ++frontier_count;
            }
        }
    }

    for (int depth = 0; depth < max_depth && frontier_count > 0; ++depth) {
        int next_count = 0;

        for (int i = 0; i < frontier_count; ++i) {
            int base = frontier_a[i];
            if (num < base) {
                continue;
            }

            for (int d = 0; d <= 9; ++d) {
                int candidate = base + d;
                if (candidate > num) {
                    break;
                }

                if (best_depth[candidate] == -1 || best_depth[candidate] > depth + 1) {
                    best_depth[candidate] = depth + 1;
                    if (next_count < frontier_capacity) {
                        frontier_b[next_count] = candidate;
                        ++next_count;
                    }
                }
            }
        }

        int *tmp = frontier_a;
        frontier_a = frontier_b;
        frontier_b = tmp;
        frontier_count = next_count;
    }

    int reduced_sum = 0;
    for (int i = 0; i <= num; i += reduce_stride) {
        if (best_depth[i] >= 0) {
            reduced_sum += i;
        }
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_digit_sum_frontier(int num, int max_depth, const int *seed_sums, int seed_count, int *frontier_a, int *frontier_b, int frontier_capacity, int *best_depth, int reduce_stride)
{
    if (num < 0 || max_depth < 0 || frontier_capacity <= 0 ||
        seed_sums == 0 || frontier_a == 0 || frontier_b == 0 || best_depth == 0) {
        return 0;
    }

    if (reduce_stride < 1) {
        reduce_stride = 1;
    }

    {
        int count = num + 1;
        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(best_depth + i, vneg1, vl);
            i += (int)vl;
        }
    }

    int frontier_count = 0;
    for (int i = 0; i < seed_count; ++i) {
        int s = seed_sums[i];
        if (s < 0 || s > num) {
            continue;
        }
        if (best_depth[s] == -1) {
            best_depth[s] = 0;
            if (frontier_count < frontier_capacity) {
                frontier_a[frontier_count] = s;
                ++frontier_count;
            }
        }
    }

    for (int depth = 0; depth < max_depth && frontier_count > 0; ++depth) {
        int next_count = 0;

        for (int i = 0; i < frontier_count; ++i) {
            int base = frontier_a[i];
            if (num < base) {
                continue;
            }

            for (int d = 0; d <= 9; ++d) {
                int candidate = base + d;
                if (candidate > num) {
                    break;
                }

                if (best_depth[candidate] == -1 || best_depth[candidate] > depth + 1) {
                    best_depth[candidate] = depth + 1;
                    if (next_count < frontier_capacity) {
                        frontier_b[next_count] = candidate;
                        ++next_count;
                    }
                }
            }
        }

        int *tmp = frontier_a;
        frontier_a = frontier_b;
        frontier_b = tmp;
        frontier_count = next_count;
    }

    int reduced_sum = 0;
    {
        const int count = (num / reduce_stride) + 1;
        const ptrdiff_t byte_stride = (ptrdiff_t)reduce_stride * (ptrdiff_t)sizeof(int32_t);

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        const vuint32m1_t vid_u32 = __riscv_vid_v_u32m1(vlmax);

        const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);
        const vint64m1_t vzero64_1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int k = 0; k < count; k += (int)vlmax) {
            const int remaining = count - k;
            const vbool32_t m_active =
                __riscv_vmsltu_vx_u32m1_b32(vid_u32, (unsigned)remaining, vlmax);

            const int32_t *base = (const int32_t *)(best_depth + (ptrdiff_t)k * (ptrdiff_t)reduce_stride);
            const vint32m1_t vdepth = __riscv_vlse32_v_i32m1_m(m_active, base, byte_stride, vlmax);

            vbool32_t m_keep = __riscv_vmsge_vx_i32m1_b32(vdepth, 0, vlmax);
            m_keep = __riscv_vmand_mm_b32(m_active, m_keep, vlmax);

            vuint32m1_t vpos_u = __riscv_vadd_vx_u32m1(vid_u32, (uint32_t)k, vlmax);
            vpos_u = __riscv_vmul_vx_u32m1(vpos_u, (uint32_t)reduce_stride, vlmax);
            const vint32m1_t vpos = __riscv_vreinterpret_v_u32m1_i32m1(vpos_u);

            const vint64m2_t vpos64 = __riscv_vwmul_vv_i64m2(vpos, vone32, vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m_keep, vacc, vpos64, vlmax);
        }

        const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64_1, vlmax);
        reduced_sum = (int)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    return reduced_sum;
}

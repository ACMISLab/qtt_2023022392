/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4417
 * Dataset record id: teacher::codenet_ab135dad933e0510_variant_a::grounded_direct_v1
 * sample_id: codenet_ab135dad933e0510_variant_a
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
long long reduce_stride_clamped(int *arr, int size, int stride, int limit)
{
    if (arr == 0 || size <= 0 || stride <= 0) {
        return 0;
    }

    int bound = (limit < 0) ? -limit : limit;
    long long total = 0;

    for (int lane = 0; lane < stride && lane < size; ++lane) {
        long long lane_sum = 0;
        for (int i = lane; i < size; i += stride) {
            int *cur = arr + i;
            int v = *cur;

            if (v > bound) {
                v = bound + (v - bound) / 4;
            } else if (v < -bound) {
                v = -bound + (v + bound) / 4;
            }

            if (i >= stride) {
                int prev = arr[i - stride];
                if (v < prev) {
                    v = (v + prev) / 2;
                }
            }

            *cur = v;
            lane_sum += (long long)v;

            if ((i + stride) < size && (v & 1) == 0) {
                arr[i + stride] += v / 16;
            }
        }
        total += lane_sum;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_clamped(int *arr, int size, int stride, int limit)
{
    if (arr == 0 || size <= 0 || stride <= 0) {
        return 0;
    }

    int bound = (limit < 0) ? -limit : limit;

    if (stride == 1) {
        long long total = 0;
        for (int i = 0; i < size; ++i) {
            int v = arr[i];

            if (v > bound) {
                v = bound + (v - bound) / 4;
            } else if (v < -bound) {
                v = -bound + (v + bound) / 4;
            }

            if (i >= 1) {
                int prev = arr[i - 1];
                if (v < prev) {
                    v = (v + prev) / 2;
                }
            }

            arr[i] = v;
            total += (long long)v;

            if ((i + 1) < size && (v & 1) == 0) {
                arr[i + 1] += v / 16;
            }
        }
        return total;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    const ptrdiff_t n = (ptrdiff_t)size;
    const ptrdiff_t s = (ptrdiff_t)stride;

    for (ptrdiff_t base = 0; base < n; base += s) {
        ptrdiff_t block_len = n - base;
        if (block_len > s) {
            block_len = s;
        }

        ptrdiff_t seg = 0;
        while (seg < block_len) {
            ptrdiff_t remaining = block_len - seg;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const ptrdiff_t idx = base + seg;
            int *cur = arr + idx;

            vint32m1_t vv = __riscv_vle32_v_i32m1(cur, vl);

            const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, bound, vl);
            const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, -bound, vl);

            vint32m1_t t_gt = __riscv_vsub_vx_i32m1(vv, bound, vl);
            t_gt = __riscv_vdiv_vx_i32m1(t_gt, 4, vl);
            const vint32m1_t v_gt = __riscv_vadd_vx_i32m1(t_gt, bound, vl);
            const vint32m1_t delta_gt = __riscv_vsub_vv_i32m1(v_gt, vv, vl);
            vv = __riscv_vadd_vv_i32m1_m(m_gt, vv, delta_gt, vl);

            vint32m1_t t_lt = __riscv_vadd_vx_i32m1(vv, bound, vl);
            t_lt = __riscv_vdiv_vx_i32m1(t_lt, 4, vl);
            const vint32m1_t v_lt = __riscv_vadd_vx_i32m1(t_lt, -bound, vl);
            const vint32m1_t delta_lt = __riscv_vsub_vv_i32m1(v_lt, vv, vl);
            vv = __riscv_vadd_vv_i32m1_m(m_lt, vv, delta_lt, vl);

            if (base >= s) {
                const vint32m1_t vprev = __riscv_vle32_v_i32m1(arr + idx - s, vl);
                const vint32m1_t diff = __riscv_vsub_vv_i32m1(vv, vprev, vl);
                const vbool32_t m_ltprev = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);

                vint32m1_t vavg = __riscv_vadd_vv_i32m1(vv, vprev, vl);
                vavg = __riscv_vdiv_vx_i32m1(vavg, 2, vl);
                const vint32m1_t delta_avg = __riscv_vsub_vv_i32m1(vavg, vv, vl);
                vv = __riscv_vadd_vv_i32m1_m(m_ltprev, vv, delta_avg, vl);
            }

            __riscv_vse32_v_i32m1(cur, vv, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vv, 0, vl), vl);

            const ptrdiff_t next_idx = idx + s;
            if (next_idx < n) {
                ptrdiff_t next_rem = n - next_idx;
                size_t vl_update = vl;
                if (vl_update > (size_t)next_rem) {
                    vl_update = (size_t)next_rem;
                }

                const vint32m1_t vbit = __riscv_vand_vx_i32m1(vv, 1, vl_update);
                const vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vbit, 0, vl_update);

                const vint32m1_t vdelta = __riscv_vdiv_vx_i32m1(vv, 16, vl_update);
                vint32m1_t vnext = __riscv_vle32_v_i32m1(arr + next_idx, vl_update);
                vnext = __riscv_vadd_vv_i32m1_m(meven, vnext, vdelta, vl_update);
                __riscv_vse32_v_i32m1(arr + next_idx, vnext, vl_update);
            }

            seg += (ptrdiff_t)vl;
        }
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));
}

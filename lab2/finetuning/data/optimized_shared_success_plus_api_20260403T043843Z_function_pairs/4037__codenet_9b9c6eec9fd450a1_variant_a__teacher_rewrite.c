/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4037
 * Dataset record id: teacher::codenet_9b9c6eec9fd450a1_variant_a::grounded_direct_v1
 * sample_id: codenet_9b9c6eec9fd450a1_variant_a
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
int ensure_strided_guard_and_reduce(int *a, const int *w, int n, int stride, int guard, long long *score) {
    if (a == 0 || w == 0 || score == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int inserted = 0;
    long long total = 0;

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int has_guard = 0;

        for (int idx = lane; idx < n; idx += stride) {
            if (a[idx] == guard) {
                has_guard = 1;
                break;
            }
        }

        if (!has_guard) {
            a[lane] = guard;
            ++inserted;
        }

        for (int idx = lane; idx < n; idx += stride) {
            if (a[idx] < 0 && idx + stride < n) {
                a[idx + stride] += a[idx] / 3;
            }
            total += (long long)a[idx] * (long long)w[idx];
        }
    }

    *score = total;
    return inserted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ensure_strided_guard_and_reduce(int *a, const int *w, int n, int stride, int guard, long long *score)
{
    if (a == 0 || w == 0 || score == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int inserted = 0;
    int lane_count = (stride < n) ? stride : n;

    for (int lane = 0; lane < lane_count; ++lane) {
        int has_guard = 0;
        for (int idx = lane; idx < n; idx += stride) {
            if (a[idx] == guard) {
                has_guard = 1;
                break;
            }
        }
        if (!has_guard) {
            a[lane] = guard;
            ++inserted;
        }
    }

    int carry[lane_count];
    for (int lane = 0; lane < lane_count; ++lane) {
        carry[lane] = 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)lane_count);
    vint64m2_t vtotal = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int base = 0; base < n; base += stride) {
        int lanes_step = lane_count;
        if (base + lanes_step > n) {
            lanes_step = n - base;
        }

        int next_lanes_step = 0;
        if (base + stride < n) {
            next_lanes_step = lane_count;
            if (base + stride + next_lanes_step > n) {
                next_lanes_step = n - (base + stride);
            }
        }

        for (int off = 0; off < lanes_step; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lanes_step - off));

            vint32m1_t va = __riscv_vle32_v_i32m1(a + base + off, vl);
            vint32m1_t vc = __riscv_vle32_v_i32m1(carry + off, vl);
            vint32m1_t vy = __riscv_vadd_vv_i32m1(va, vc, vl);
            __riscv_vse32_v_i32m1(a + base + off, vy, vl);

            vint32m1_t vw = __riscv_vle32_v_i32m1(w + base + off, vl);
            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vy, vw, vl);
            vtotal = __riscv_vadd_vv_i64m2(vtotal, vprod, vl);

            if (off < next_lanes_step) {
                int remain_next = next_lanes_step - off;
                size_t vl_carry = vl;
                if ((int)vl_carry > remain_next) {
                    vl_carry = (size_t)remain_next;
                }

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vy, 0, vl_carry);
                vint32m1_t vdiv3 = __riscv_vdiv_vx_i32m1(vy, 3, vl_carry);
                vint32m1_t vmask = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl_carry), -1, mneg, vl_carry);
                vint32m1_t vcar = __riscv_vand_vv_i32m1(vdiv3, vmask, vl_carry);
                __riscv_vse32_v_i32m1(carry + off, vcar, vl_carry);
            }

            off += (int)vl;
        }
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vtotal, vzero, vlmax);
    int64_t sum_buf[1];
    __riscv_vse64_v_i64m1(sum_buf, vred, 1);
    *score = (long long)sum_buf[0];
    return inserted;
}

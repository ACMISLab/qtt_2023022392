/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5200
 * Dataset record id: teacher::codenet_ce1f42d68528cf08_variant_a::grounded_direct_v1
 * sample_id: codenet_ce1f42d68528cf08_variant_a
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
int strided_conditional_reduce(const int *src, int n, int stride, int rounds, int threshold, int *state) {
    if (src == 0 || state == 0 || n <= 0 || stride <= 0 || rounds <= 0) return 0;
    if (stride > n / 10) return 0;

    int width = n - 9 * stride;
    for (int i = 0; i < width; ++i) {
        state[i] = 0;
    }

    int total = 0;
    for (int step = 0; step < rounds; ++step) {
        int round_sum = 0;
        int base = step * stride;
        for (int i = 0; i < width; ++i) {
            int best = state[i];
            for (int k = 0; k < 10; ++k) {
                int idx = base + i + k * stride;
                if (idx >= n) break;

                int x = src[idx];
                int candidate = state[i] + x;
                if (x < threshold) {
                    candidate -= (threshold - x);
                } else {
                    candidate += (x - threshold) / 2;
                }
                if ((x & 1) == 0) {
                    candidate += 1;
                }
                if (candidate > best) {
                    best = candidate;
                }
            }
            state[i] = best;
            round_sum += best;
        }
        total += round_sum;
        if (round_sum == 0) {
            break;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_reduce(const int *src, int n, int stride, int rounds, int threshold, int *state)
{
    if (src == 0 || state == 0 || n <= 0 || stride <= 0 || rounds <= 0) return 0;
    if (stride > n / 10) return 0;

    int width = n - 9 * stride;
    size_t vl = __riscv_vsetvl_e32m1((size_t)width);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    int width_vec = width - (width % (int)vl);
    for (int i = 0; i < width_vec; i += (int)vl) {
        __riscv_vse32_v_i32m1(state + i, vzero, vl);
    }
    for (int i = width_vec; i < width; ++i) state[i] = 0;

    int total = 0;
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    for (int step = 0; step < rounds; ++step) {
        vint32m1_t vsum = vzero;
        int round_sum_tail = 0;
        int base = step * stride;

        for (int i = 0; i < width_vec; i += (int)vl) {
            vint32m1_t vstate = __riscv_vle32_v_i32m1(state + i, vl);
            vint32m1_t vbest = vstate;

            for (int k = 0; k < 10; ++k) {
                int idx0 = base + i + k * stride;
                if (idx0 >= n) break;

                size_t rem = (size_t)(n - idx0);
                vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);
                vint32m1_t vx = __riscv_vle32_v_i32m1_m(mvalid, src + idx0, vl);

                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vstate, vx, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vx, threshold, vl);
                vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
                vint32m1_t vcand_ge = __riscv_vadd_vv_i32m1(vcand, vhalf, vl);
                vint32m1_t vcand_lt = __riscv_vadd_vv_i32m1(vcand, vdiff, vl);
                vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vx, threshold, vl);
                vcand = __riscv_vmerge_vvm_i32m1(vcand_ge, vcand_lt, mlt, vl);

                vint32m1_t vodd = __riscv_vand_vx_i32m1(vx, 1, vl);
                vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vodd, 0, vl);
                vcand = __riscv_vadd_vx_i32m1_m(meven, vcand, 1, vl);

                vbest = __riscv_vmax_vv_i32m1_m(mvalid, vbest, vcand, vl);
            }

            __riscv_vse32_v_i32m1(state + i, vbest, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbest, vl);
        }

        for (int i = width_vec; i < width; ++i) {
            int best = state[i];
            for (int k = 0; k < 10; ++k) {
                int idx = base + i + k * stride;
                if (idx >= n) break;

                int x = src[idx];
                int candidate = state[i] + x;
                if (x < threshold) {
                    candidate -= (threshold - x);
                } else {
                    candidate += (x - threshold) / 2;
                }
                if ((x & 1) == 0) {
                    candidate += 1;
                }
                if (candidate > best) best = candidate;
            }
            state[i] = best;
            round_sum_tail += best;
        }

        vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        int round_sum = __riscv_vmv_x_s_i32m1_i32(vrs) + round_sum_tail;

        total += round_sum;
        if (round_sum == 0) {
            break;
        }
    }

    return total;
}

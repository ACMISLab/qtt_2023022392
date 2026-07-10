/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4843
 * Dataset record id: teacher::codenet_bd9a1c498c42ef30_variant_a::grounded_direct_v1
 * sample_id: codenet_bd9a1c498c42ef30_variant_a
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
int count_stride_subset_sum(const int *data, int length, int pick, int target, int stride) {
    if (data == 0 || length <= 0 || pick <= 0 || stride <= 0) {
        return 0;
    }

    int logical_len = (length - 1) / stride + 1;
    if (pick > logical_len || pick > 64) {
        return 0;
    }

    int chosen_idx[64];
    int sum_before[64];
    int depth = 0;
    int next = 0;
    int current_sum = 0;
    int matches = 0;

    while (1) {
        while (next <= logical_len - (pick - depth)) {
            chosen_idx[depth] = next;
            sum_before[depth] = current_sum;
            current_sum += *(data + next * stride);
            depth++;

            if (depth == pick) {
                if (current_sum == target) {
                    matches++;
                }
                depth--;
                current_sum = sum_before[depth];
                next = chosen_idx[depth] + 1;
            } else {
                next = chosen_idx[depth - 1] + 1;
            }
        }

        if (depth == 0) {
            break;
        }

        depth--;
        current_sum = sum_before[depth];
        next = chosen_idx[depth] + 1;
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_subset_sum(const int *data, int length, int pick, int target, int stride)
{
    if (data == 0 || length <= 0 || pick <= 0 || stride <= 0) {
        return 0;
    }

    int logical_len = (length - 1) / stride + 1;
    if (pick > logical_len || pick > 64) {
        return 0;
    }

    int gathered[logical_len];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < logical_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(logical_len - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        __riscv_vse32_v_i32m1((int32_t *)(gathered + i), vs, vl);
        i += (int)vl;
    }

    int chosen_idx[64];
    int sum_before[64];
    int depth = 0;
    int next = 0;
    int current_sum = 0;
    int matches = 0;

    while (1) {
        while (next <= logical_len - (pick - depth)) {
            if (depth == pick - 1) {
                int need = target - current_sum;
                int len = logical_len - next;

                const int32_t *p = (const int32_t *)(gathered + next);
                const size_t n_u = (size_t)len;
                const size_t vlmax = __riscv_vsetvl_e32m1(n_u);
                const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
                vint32m1_t vacc = vzero;

                for (size_t i = 0; i < n_u; i += vlmax) {
                    size_t rem = n_u - i;
                    vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m_act, p + i, vlmax);
                    v = __riscv_vmerge_vvm_i32m1(vzero, v, m_act, vlmax);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, need, vlmax);
                    meq = __riscv_vmand_mm_b32(meq, m_act, vlmax);
                    vacc = __riscv_vadd_vv_i32m1_m(meq, vacc, vone, vlmax);
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                matches += __riscv_vmv_x_s_i32m1_i32(red);
                next = logical_len;
                break;
            }

            chosen_idx[depth] = next;
            sum_before[depth] = current_sum;
            current_sum += gathered[next];
            depth++;

            if (depth == pick) {
                if (current_sum == target) {
                    matches++;
                }
                depth--;
                current_sum = sum_before[depth];
                next = chosen_idx[depth] + 1;
            } else {
                next = chosen_idx[depth - 1] + 1;
            }
        }

        if (depth == 0) {
            break;
        }

        depth--;
        current_sum = sum_before[depth];
        next = chosen_idx[depth] + 1;
    }

    return matches;
}

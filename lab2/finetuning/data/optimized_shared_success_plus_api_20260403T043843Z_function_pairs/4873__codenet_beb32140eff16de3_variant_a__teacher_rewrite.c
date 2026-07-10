/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4873
 * Dataset record id: teacher::codenet_beb32140eff16de3_variant_a::grounded_direct_v1
 * sample_id: codenet_beb32140eff16de3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int reduce_cycle_stride(const int *next_idx, const float *values, int n, int start,
                        int step, float threshold, float *sum_out, float *max_out) {
    if (next_idx == 0 || values == 0 || sum_out == 0 || max_out == 0 || n <= 0) {
        return -1;
    }
    if (start < 0 || start >= n) {
        return -1;
    }
    if (step <= 0) {
        step = 1;
    }

    int slow = start;
    int fast = start;
    int moves = 0;

    while (moves < n) {
        int s_next = next_idx[slow];
        int f_next = next_idx[fast];
        if (s_next < 0 || s_next >= n || f_next < 0 || f_next >= n) {
            return -1;
        }

        int f_next2 = next_idx[f_next];
        if (f_next2 < 0 || f_next2 >= n) {
            return -1;
        }

        slow = s_next;
        fast = f_next2;
        moves++;

        if (slow == fast) {
            break;
        }
    }

    if (moves == n) {
        return -1;
    }

    int entry = start;
    while (entry != slow) {
        int e_next = next_idx[entry];
        int s_next = next_idx[slow];
        if (e_next < 0 || e_next >= n || s_next < 0 || s_next >= n) {
            return -1;
        }
        entry = e_next;
        slow = s_next;
    }

    float sum = 0.0f;
    float maxv = values[entry];
    int idx = entry;
    int k = 0;

    while (1) {
        float v = *(values + idx);

        if ((k % step) == 0) {
            if (v >= threshold) {
                sum += v;
            } else {
                sum -= 0.5f * v;
            }
        }

        if (v > maxv) {
            maxv = v;
        }

        idx = next_idx[idx];
        if (idx < 0 || idx >= n) {
            return -1;
        }

        k++;
        if (idx == entry || k > n) {
            break;
        }
    }

    if (k > n) {
        return -1;
    }

    *sum_out = sum;
    *max_out = maxv;
    return entry;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_cycle_stride(const int *next_idx, const float *values, int n, int start, int step, float threshold, float *sum_out, float *max_out)
{
    if (next_idx == 0 || values == 0 || sum_out == 0 || max_out == 0 || n <= 0) {
        return -1;
    }
    if (start < 0 || start >= n) {
        return -1;
    }
    if (step <= 0) {
        step = 1;
    }

    int slow = start;
    int fast = start;
    int moves = 0;

    while (moves < n) {
        int s_next = next_idx[slow];
        int f_next = next_idx[fast];
        if (s_next < 0 || s_next >= n || f_next < 0 || f_next >= n) {
            return -1;
        }

        int f_next2 = next_idx[f_next];
        if (f_next2 < 0 || f_next2 >= n) {
            return -1;
        }

        slow = s_next;
        fast = f_next2;
        moves++;

        if (slow == fast) {
            break;
        }
    }

    if (moves == n) {
        return -1;
    }

    int entry = start;
    while (entry != slow) {
        int e_next = next_idx[entry];
        int s_next = next_idx[slow];
        if (e_next < 0 || e_next >= n || s_next < 0 || s_next >= n) {
            return -1;
        }
        entry = e_next;
        slow = s_next;
    }

    float gathered[n];
    int idx = entry;
    int k = 0;
    float maxv = values[entry];

    while (1) {
        float v = values[idx];
        gathered[k] = v;
        if (v > maxv) {
            maxv = v;
        }

        idx = next_idx[idx];
        if (idx < 0 || idx >= n) {
            return -1;
        }

        k++;
        if (idx == entry || k > n) {
            break;
        }
    }

    if (k > n) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
    vfloat32m1_t vsum_acc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int j = 0; j < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - j));
        vfloat32m1_t vv = __riscv_vle32_v_f32m1(gathered + j, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idxv = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
        vuint32m1_t rem = __riscv_vremu_vx_u32m1(idxv, (uint32_t)step, vl);
        vbool32_t m_sel = __riscv_vmseq_vx_u32m1_b32(rem, 0, vl);

        vbool32_t m_ge = __riscv_vmfge_vf_f32m1_b32(vv, threshold, vl);
        vfloat32m1_t vhalfneg = __riscv_vfmul_vf_f32m1(vv, -0.5f, vl);
        vfloat32m1_t vterm = __riscv_vmerge_vvm_f32m1(vhalfneg, vv, m_ge, vl);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vterm = __riscv_vmerge_vvm_f32m1(vzero, vterm, m_sel, vl);

        vsum_acc = __riscv_vfadd_vv_f32m1(vsum_acc, vterm, vl);
        j += (int)vl;
    }

    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vsum_acc, vinit, vlmax);
    float out[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_f32m1(out, vsum, vl1);

    *sum_out = out[0];
    *max_out = maxv;
    return entry;
}

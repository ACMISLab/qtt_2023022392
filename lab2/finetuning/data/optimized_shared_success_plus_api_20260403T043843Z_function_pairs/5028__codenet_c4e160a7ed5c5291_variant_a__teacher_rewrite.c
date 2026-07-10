/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5028
 * Dataset record id: teacher::codenet_c4e160a7ed5c5291_variant_a::grounded_direct_v1
 * sample_id: codenet_c4e160a7ed5c5291_variant_a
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
int build_strided_phase_score(const int *data, int length, int stride, int period, int clamp, int *phase_bins, int bin_count)
{
    if (data == 0 || phase_bins == 0 || length <= 0 || stride <= 0 || period <= 0 || clamp <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count; ++i) {
        phase_bins[i] = 0;
    }

    int idx = 0;
    int prefix = 0;
    int score = 0;

    for (int step = 0; step < length; ++step) {
        int value = *(data + idx);
        prefix += value;

        int phase = prefix % period;
        if (phase < 0) {
            phase += period;
        }

        int bin = phase % bin_count;
        phase_bins[bin] += value;

        if (phase_bins[bin] > clamp) {
            score += phase_bins[bin] - clamp;
            phase_bins[bin] = clamp;
        } else if (phase_bins[bin] < -clamp) {
            score += -clamp - phase_bins[bin];
            phase_bins[bin] = -clamp;
        } else if ((bin & 1) == 0) {
            score += phase_bins[bin];
        } else {
            score -= phase_bins[bin] / 2;
        }

        idx += stride;
        while (idx >= length) {
            idx -= length;
        }
    }

    int reduced = 0;
    for (int i = 0; i < bin_count; ++i) {
        reduced += phase_bins[i];
    }

    return reduced + score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_phase_score(const int *data, int length, int stride, int period, int clamp, int *phase_bins, int bin_count)
{
    if (data == 0 || phase_bins == 0 || length <= 0 || stride <= 0 || period <= 0 || clamp <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(phase_bins + i, vz, vl);
        i += (int)vl;
    }

    int idx = 0;
    int prefix = 0;
    int score = 0;
    const int stride_mod = stride % length;

    for (int step = 0; step < length; ++step) {
        int value = data[idx];
        prefix += value;

        int phase = prefix % period;
        if (phase < 0) {
            phase += period;
        }

        int bin = phase % bin_count;
        int updated = phase_bins[bin] + value;
        phase_bins[bin] = updated;

        if (updated > clamp) {
            score += updated - clamp;
            phase_bins[bin] = clamp;
        } else if (updated < -clamp) {
            score += -clamp - updated;
            phase_bins[bin] = -clamp;
        } else if ((bin & 1) == 0) {
            score += updated;
        } else {
            score -= updated / 2;
        }

        idx += stride_mod;
        if (idx >= length) {
            idx -= length;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - i));
        vint32m1_t vb = __riscv_vle32_v_i32m1(phase_bins + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vb, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    int reduced = __riscv_vmv_x_s_i32m1_i32(vred);
    return reduced + score;
}

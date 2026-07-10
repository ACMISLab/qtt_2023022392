/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4206
 * Dataset record id: teacher::codenet_a169f658e95af144_variant_a::grounded_direct_v1
 * sample_id: codenet_a169f658e95af144_variant_a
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
int accumulate_pruned_signal(int n, int *mask, const int *signal, int bias) {
    int kept = 0;
    int total = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }

        int pivot = signal[i];
        kept++;
        total += pivot;

        int stride = i + 1;
        for (int j = i + stride; j < n; j += stride) {
            int delta = signal[j] - pivot;
            if (delta <= bias) {
                *(mask + j) = 0;
            } else if (*(mask + j) > 1) {
                *(mask + j) -= 1;
            }
        }
    }

    for (int k = 0; k < n; ++k) {
        if (mask[k] != 0) {
            total += signal[k] / (k + 1);
        }
    }

    return total + kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_pruned_signal(int n, int *mask, const int *signal, int bias)
{
    int kept = 0;
    int total = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }

        int pivot = signal[i];
        kept++;
        total += pivot;

        int stride = i + 1;
        for (int j = i + stride; j < n; j += stride) {
            int delta = signal[j] - pivot;
            if (delta <= bias) {
                mask[j] = 0;
            } else if (mask[j] > 1) {
                mask[j] -= 1;
            }
        }
    }

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int k = 0; k < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(mask + k), vl);
            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(signal + k), vl);

            vbool32_t mkeep = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vden_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(k + 1), vl);
            vint32m1_t vden = __riscv_vreinterpret_v_u32m1_i32m1(vden_u);

            vint32m1_t vq = __riscv_vdiv_vv_i32m1(vs, vden, vl);
            vint32m1_t vq0 = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vq, mkeep, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vq0, vl);

            k += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vlmax);
        total += __riscv_vmv_x_s_i32m1_i32(red);
    }

    return total + kept;
}

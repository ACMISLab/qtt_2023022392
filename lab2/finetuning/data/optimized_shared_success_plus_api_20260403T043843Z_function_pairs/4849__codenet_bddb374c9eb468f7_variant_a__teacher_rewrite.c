/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4849
 * Dataset record id: teacher::codenet_bddb374c9eb468f7_variant_a::grounded_direct_v1
 * sample_id: codenet_bddb374c9eb468f7_variant_a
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
int sieve_style_stride_reduce(const int *x, int n, int stride, int *mask, int *picked) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int picked_count = 0;
    int acc = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] > 0) {
            picked[picked_count++] = i;
            acc += x[i];

            int step = i + stride;
            for (int j = i + step; j < n; j += step) {
                int diff = x[j] - x[i];
                if (diff <= 0) {
                    mask[j] = 0;
                } else if (((j - i) % stride) == 0) {
                    mask[j] -= 1;
                    if (mask[j] < 0) {
                        mask[j] = 0;
                    }
                    acc += diff;
                }
            }
        } else if ((i % stride) == 0) {
            acc -= x[i] / 2;
        }
    }

    for (int t = 0; t < picked_count; ++t) {
        int idx = picked[t];
        const int *ptr = x + idx;
        if ((t & 1) == 0) {
            acc += *ptr;
        } else {
            acc -= *ptr / (stride + 1);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_style_stride_reduce(const int *x, int n, int stride, int *mask, int *picked)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int picked_count = 0;
    int acc = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] > 0) {
            picked[picked_count++] = i;
            acc += x[i];

            int step = i + stride;
            int j = i + step;
            if (j < n) {
                ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
                int remain0 = ((n - 1 - j) / step) + 1;
                size_t vl_acc = __riscv_vsetvl_e32m1((size_t)remain0);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

                while (j < n) {
                    int remain = ((n - 1 - j) / step) + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

                    vint32m1_t vx = __riscv_vlse32_v_i32m1(x + j, byte_stride, vl);
                    vint32m1_t vm = __riscv_vlse32_v_i32m1(mask + j, byte_stride, vl);

                    vint32m1_t diff = __riscv_vsub_vx_i32m1(vx, x[i], vl);
                    vbool32_t diff_le0 = __riscv_vmsle_vx_i32m1_b32(diff, 0, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t delta =
                        __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, (uint32_t)step, vl), (uint32_t)(j - i), vl);
                    vuint32m1_t remv = __riscv_vremu_vx_u32m1(delta, (uint32_t)stride, vl);
                    vbool32_t mod0 = __riscv_vmseq_vx_u32m1_b32(remv, 0, vl);

                    vint32m1_t dec = __riscv_vadd_vx_i32m1(vm, -1, vl);
                    vbool32_t dec_neg = __riscv_vmslt_vx_i32m1_b32(dec, 0, vl);
                    vint32m1_t dec_clamped = __riscv_vmerge_vxm_i32m1(dec, 0, dec_neg, vl);

                    vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vm, dec_clamped, mod0, vl);
                    vout = __riscv_vmerge_vxm_i32m1(vout, 0, diff_le0, vl);
                    __riscv_vsse32_v_i32m1(mask + j, byte_stride, vout, vl);

                    vint32m1_t diff_pos = __riscv_vmerge_vxm_i32m1(diff, 0, diff_le0, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t diff_add = __riscv_vmerge_vvm_i32m1(vzero, diff_pos, mod0, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, diff_add, vl);

                    j += (int)vl * step;
                }

                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl_acc);
                vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vz, vl_acc);
                int sum;
                __riscv_vse32_v_i32m1(&sum, vsum, 1);
                acc += sum;
            }
        } else if ((i % stride) == 0) {
            acc -= x[i] / 2;
        }
    }

    for (int t = 0; t < picked_count; ++t) {
        int idx = picked[t];
        const int *ptr = x + idx;
        if ((t & 1) == 0) {
            acc += *ptr;
        } else {
            acc -= *ptr / (stride + 1);
        }
    }

    return acc;
}

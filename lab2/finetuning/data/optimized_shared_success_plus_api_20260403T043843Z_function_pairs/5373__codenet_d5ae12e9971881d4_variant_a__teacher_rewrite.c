/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5373
 * Dataset record id: teacher::codenet_d5ae12e9971881d4_variant_a::grounded_direct_v1
 * sample_id: codenet_d5ae12e9971881d4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
double selective_stride_update(const double *input, int n, int stride, double trigger, double *score, int *mask) {
    if (n <= 0) {
        return 0.0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        score[i] = 0.0;
        mask[i] = 0;
    }

    for (int start = 0; start < stride && start < n; ++start) {
        for (int i = start; i < n; i += stride) {
            double v = input[i];
            if (v >= trigger) {
                mask[i] = 1;
                score[i] += v;
                for (int j = i + stride; j < n; j += stride) {
                    double d = v - input[j];
                    if (d > 0.0) {
                        score[j] += 0.5 * d;
                        mask[j] = 1;
                    }
                }
            } else if (i - stride >= 0 && mask[i - stride]) {
                score[i] += 0.25 * (input[i - stride] - v);
            }
        }
    }

    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        if (mask[i]) {
            total += score[i];
        } else {
            total -= 0.1 * input[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double selective_stride_update(const double *input, int n, int stride, double trigger, double *score, int *mask)
{
    if (n <= 0) {
        return 0.0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(score + i, vz, vl);
            i += (int)vl;
        }
    }
    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(mask + i), vz, vl);
            i += (int)vl;
        }
    }

    ptrdiff_t byte_stride_d = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    ptrdiff_t byte_stride_i = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int start = 0; start < stride && start < n; ++start) {
        for (int i = start; i < n; i += stride) {
            double v = input[i];
            if (v >= trigger) {
                mask[i] = 1;
                score[i] += v;

                int first_j = i + stride;
                if (first_j < n) {
                    int count = (n - first_j + stride - 1) / stride;
                    int done = 0;
                    while (done < count) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - done));
                        const double *in_base = input + (ptrdiff_t)first_j + (ptrdiff_t)done * (ptrdiff_t)stride;
                        double *score_base = score + (ptrdiff_t)first_j + (ptrdiff_t)done * (ptrdiff_t)stride;
                        int *mask_base = mask + (ptrdiff_t)first_j + (ptrdiff_t)done * (ptrdiff_t)stride;

                        vfloat64m1_t vin = __riscv_vlse64_v_f64m1(in_base, byte_stride_d, vl);
                        vfloat64m1_t vscore = __riscv_vlse64_v_f64m1(score_base, byte_stride_d, vl);

                        vfloat64m1_t vv = __riscv_vfmv_v_f_f64m1(v, vl);
                        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vv, vin, vl);
                        vbool64_t mpos = __riscv_vmfgt_vf_f64m1_b64(vd, 0.0, vl);
                        vfloat64m1_t vadd = __riscv_vfmul_vf_f64m1(vd, 0.5, vl);

                        vfloat64m1_t vupd = __riscv_vfadd_vv_f64m1(vscore, vadd, vl);
                        vscore = __riscv_vmerge_vvm_f64m1(vscore, vupd, mpos, vl);
                        __riscv_vsse64_v_f64m1(score_base, byte_stride_d, vscore, vl);

                        vint32mf2_t vmask = __riscv_vlse32_v_i32mf2((const int32_t *)mask_base, byte_stride_i, vl);
                        vint32mf2_t vone = __riscv_vmv_v_x_i32mf2(1, vl);
                        vmask = __riscv_vmerge_vvm_i32mf2(vmask, vone, mpos, vl);
                        __riscv_vsse32_v_i32mf2((int32_t *)mask_base, byte_stride_i, vmask, vl);

                        done += (int)vl;
                    }
                }
            } else if (i - stride >= 0 && mask[i - stride]) {
                score[i] += 0.25 * (input[i - stride] - v);
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - idx));
        vfloat64m1_t vscore = __riscv_vle64_v_f64m1(score + idx, vl);
        vfloat64m1_t vin = __riscv_vle64_v_f64m1(input + idx, vl);
        vint32mf2_t vmask = __riscv_vle32_v_i32mf2((const int32_t *)(mask + idx), vl);
        vbool64_t mon = __riscv_vmsne_vx_i32mf2_b64(vmask, 0, vl);

        vfloat64m1_t vneg = __riscv_vfmul_vf_f64m1(vin, -0.1, vl);
        vfloat64m1_t vcontrib = __riscv_vmerge_vvm_f64m1(vneg, vscore, mon, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, vcontrib, vl);
        idx += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t red = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}

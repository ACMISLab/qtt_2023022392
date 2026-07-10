/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1580
 * Dataset record id: teacher::codenet_38649c618775e32f_variant_a::grounded_direct_v1
 * sample_id: codenet_38649c618775e32f_variant_a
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
double sieve_like_strided_reduce(const double *arr, int n, int stride, int *is_active, int *selected, int selected_cap) {
    double total = 0.0;
    int out = 0;

    if (n < 2 || stride <= 0) {
        return 0.0;
    }

    for (int i = 2; i <= n; ++i) {
        if (is_active[i] != 0) {
            double pivot = arr[(i - 1) * stride];

            if (selected != 0 && out < selected_cap) {
                selected[out] = i;
            }
            out++;
            total += pivot;

            for (int j = i + i; j <= n; j += i) {
                int idx = (j - 1) * stride;
                double v = arr[idx];

                if (v <= pivot) {
                    is_active[j] = 0;
                } else {
                    is_active[j] = 1;
                    total += (v - pivot);
                }
            }
        }
    }

    if (selected_cap > 0 && out > selected_cap) {
        total -= (double)(out - selected_cap);
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sieve_like_strided_reduce(const double *arr, int n, int stride, int *is_active, int *selected, int selected_cap)
{
    double total = 0.0;
    int out = 0;

    if (n < 2 || stride <= 0) {
        return 0.0;
    }

    int32_t *active32 = (int32_t *)is_active;

    for (int i = 2; i <= n; ++i) {
        if (active32[i] != 0) {
            double pivot = arr[(ptrdiff_t)(i - 1) * (ptrdiff_t)stride];

            if (selected != 0 && out < selected_cap) {
                selected[out] = i;
            }
            out++;
            total += pivot;

            int j = i + i;
            if (j <= n) {
                ptrdiff_t byte_stride_vals =
                    (ptrdiff_t)i * (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
                ptrdiff_t byte_stride_act = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

                int rem0 = (n - j) / i + 1;
                size_t vlmax = __riscv_vsetvl_e64m1((size_t)rem0);
                vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

                while (j <= n) {
                    int rem = (n - j) / i + 1;
                    size_t vl = __riscv_vsetvl_e64m1((size_t)rem);

                    const double *p = arr + (ptrdiff_t)(j - 1) * (ptrdiff_t)stride;
                    vfloat64m1_t vv = __riscv_vlse64_v_f64m1(p, byte_stride_vals, vl);
                    vbool64_t mgt = __riscv_vmfgt_vf_f64m1_b64(vv, pivot, vl);

                    vfloat64m1_t vdiff = __riscv_vfsub_vf_f64m1(vv, pivot, vl);
                    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
                    vfloat64m1_t vdiff_pos = __riscv_vmerge_vvm_f64m1(vzero, vdiff, mgt, vl);
                    vacc = __riscv_vfadd_vv_f64m1(vacc, vdiff_pos, vl);

                    vint32mf2_t vact0 = __riscv_vmv_v_x_i32mf2(0, vl);
                    vint32mf2_t vact = __riscv_vmerge_vxm_i32mf2(vact0, 1, mgt, vl);
                    __riscv_vsse32_v_i32mf2(active32 + j, byte_stride_act, vact, vl);

                    j += (int)vl * i;
                }

                vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
                vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vinit, vlmax);
                double add = 0.0;
                __riscv_vse64_v_f64m1(&add, red, (size_t)1);
                total += add;
            }
        }
    }

    if (selected_cap > 0 && out > selected_cap) {
        total -= (double)(out - selected_cap);
    }

    return total;
}

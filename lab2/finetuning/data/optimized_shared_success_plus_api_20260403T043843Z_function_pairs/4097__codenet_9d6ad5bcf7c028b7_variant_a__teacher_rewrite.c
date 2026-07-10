/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4097
 * Dataset record id: teacher::codenet_9d6ad5bcf7c028b7_variant_a::grounded_direct_v1
 * sample_id: codenet_9d6ad5bcf7c028b7_variant_a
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
double update_with_stride_and_gate(const double *input, const double *coeff, double *output, int n, int stride, double gate)
{
    if (input == 0 || coeff == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    double reduction = 0.0;
    int write_idx = 0;

    for (int i = 0; i < n; i += stride) {
        const double *pin = input + i;
        const double *pc = coeff + i;
        double value = (*pin) * (*pc) + 0.5 * (*pin);

        if (value > gate) {
            output[write_idx] = value - gate;
        } else {
            output[write_idx] = value * 0.25;
        }

        reduction += output[write_idx];
        write_idx++;
    }

    for (int j = 1; j < write_idx; ++j) {
        output[j] += 0.1 * output[j - 1];
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double update_with_stride_and_gate(const double *input, const double *coeff, double *output, int n, int stride, double gate)
{
    if (input == 0 || coeff == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    int write_idx = (n - 1) / stride + 1;
    int done = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)write_idx);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    while (done < write_idx) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(write_idx - done));
        const double *pin = input + (ptrdiff_t)done * (ptrdiff_t)stride;
        const double *pc = coeff + (ptrdiff_t)done * (ptrdiff_t)stride;

        vfloat64m1_t vin = __riscv_vlse64_v_f64m1(pin, byte_stride, vl);
        vfloat64m1_t vcf = __riscv_vlse64_v_f64m1(pc, byte_stride, vl);
        vfloat64m1_t vmul = __riscv_vfmul_vv_f64m1(vin, vcf, vl);
        vfloat64m1_t vhalf = __riscv_vfmul_vf_f64m1(vin, 0.5, vl);
        vfloat64m1_t vval = __riscv_vfadd_vv_f64m1(vmul, vhalf, vl);

        vbool64_t m = __riscv_vmfgt_vf_f64m1_b64(vval, gate, vl);
        vfloat64m1_t vhi = __riscv_vfsub_vf_f64m1(vval, gate, vl);
        vfloat64m1_t vlo = __riscv_vfmul_vf_f64m1(vval, 0.25, vl);
        vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(vlo, vhi, m, vl);

        __riscv_vse64_v_f64m1(output + done, vout, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vout, vl);

        done += (int)vl;
    }

    double reduction = 0.0;
    double buf[vlmax];
    __riscv_vse64_v_f64m1(buf, vsum, vlmax);
    for (size_t t = 0; t < vlmax; ++t) {
        reduction += buf[t];
    }

    for (int j = 1; j < write_idx; ++j) {
        output[j] += 0.1 * output[j - 1];
    }

    return reduction;
}

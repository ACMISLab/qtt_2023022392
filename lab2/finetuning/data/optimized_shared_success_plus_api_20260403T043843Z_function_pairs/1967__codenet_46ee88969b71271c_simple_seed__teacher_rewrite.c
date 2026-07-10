/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1967
 * Dataset record id: teacher::codenet_46ee88969b71271c_simple_seed::grounded_direct_v1
 * sample_id: codenet_46ee88969b71271c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict v, int n, int a, long long b, double sum, double *restrict out)
{
    sum /= (double)a;

    const int cond = (v[0] == v[a - 1]);

    int pos = 0;
    while (pos < n) {
        const double neg = -v[pos];
        out[pos] = neg;

        const int in_range = (pos >= a) & ((long long)pos <= b);
        sum += neg * (double)(cond & in_range);

        ++pos;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict v, int n, int a, long long b, double sum, double *restrict out)
{
    sum /= (double)a;

    const int cond = (v[0] == v[a - 1]);

    long long start = (long long)a;
    long long end = b;
    if (start < 0) start = 0;
    if (end > (long long)(n - 1)) end = (long long)(n - 1);

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    const size_t vl1 = __riscv_vsetvl_e64m1(1);
    double reduce_buf[1];

    int pos = 0;
    if (!cond || end < start) {
        while (pos < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - pos));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + pos, vl);
            vfloat64m1_t vneg = __riscv_vfneg_v_f64m1(vx, vl);
            __riscv_vse64_v_f64m1(out + pos, vneg, vl);
            pos += (int)vl;
        }
        return sum;
    }

    const int start_i = (int)start;
    const int end_excl = (int)(end + 1);

    while (pos < start_i) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(start_i - pos));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + pos, vl);
        vfloat64m1_t vneg = __riscv_vfneg_v_f64m1(vx, vl);
        __riscv_vse64_v_f64m1(out + pos, vneg, vl);
        pos += (int)vl;
    }

    while (pos < end_excl) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(end_excl - pos));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + pos, vl);
        vfloat64m1_t vneg = __riscv_vfneg_v_f64m1(vx, vl);
        __riscv_vse64_v_f64m1(out + pos, vneg, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vneg, vl);
        pos += (int)vl;
    }

    while (pos < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - pos));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + pos, vl);
        vfloat64m1_t vneg = __riscv_vfneg_v_f64m1(vx, vl);
        __riscv_vse64_v_f64m1(out + pos, vneg, vl);
        pos += (int)vl;
    }

    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    __riscv_vse64_v_f64m1(reduce_buf, vred, vl1);
    sum += reduce_buf[0];

    return sum;
}

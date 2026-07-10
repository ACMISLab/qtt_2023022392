/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1070
 * Dataset record id: teacher::codenet_25b06d6c41e07941_variant_a::grounded_direct_v1
 * sample_id: codenet_25b06d6c41e07941_variant_a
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
int strided_quadratic_filter(const int *x, int n, int step, int cap, int *out) {
    int reduced = 0;
    if (x == 0 || out == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        out[i] = 0;
    }

    for (int i = step; i < n; i += step) {
        int prev = x[i - step];
        int curr = x[i];
        int score = (curr * curr + prev * prev) * step;
        if (score > cap) {
            out[i] = score - cap;
        } else {
            out[i] = score;
        }
        reduced += out[i];
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_quadratic_filter(const int *x, int n, int step, int cap, int *out)
{
    int reduced = 0;
    if (x == 0 || out == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(out + i, vz, vl);
        i += (int)vl;
    }

    int count = (n - 1) / step;
    if (count <= 0) {
        return reduced;
    }

    uintptr_t x_begin = (uintptr_t)x;
    uintptr_t x_end = x_begin + (uintptr_t)((size_t)n * sizeof(int));
    uintptr_t o_begin = (uintptr_t)out;
    uintptr_t o_end = o_begin + (uintptr_t)((size_t)n * sizeof(int));
    int overlap = (x_begin < o_end) && (o_begin < x_end);

    if (overlap) {
        for (int i = step; i < n; i += step) {
            int prev = x[i - step];
            int curr = x[i];
            int score = (curr * curr + prev * prev) * step;
            if (score > cap) {
                out[i] = score - cap;
            } else {
                out[i] = score;
            }
            reduced += out[i];
        }
        return reduced;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));

        const int *p_prev = x + j * step;
        const int *p_curr = p_prev + step;
        vint32m1_t vprev = __riscv_vlse32_v_i32m1(p_prev, byte_stride, vl);
        vint32m1_t vcurr = __riscv_vlse32_v_i32m1(p_curr, byte_stride, vl);

        vint32m1_t vprev2 = __riscv_vmul_vv_i32m1(vprev, vprev, vl);
        vint32m1_t vcurr2 = __riscv_vmul_vv_i32m1(vcurr, vcurr, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vprev2, vcurr2, vl);
        vint32m1_t vscore = __riscv_vmul_vx_i32m1(vsum, step, vl);

        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vscore, cap, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vscore, cap, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vscore, vsub, m, vl);

        __riscv_vsse32_v_i32m1(out + (j + 1) * step, byte_stride, vout, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
        j += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vlmax);
    __riscv_vse32_v_i32m1(&reduced, red, 1);
    return reduced;
}

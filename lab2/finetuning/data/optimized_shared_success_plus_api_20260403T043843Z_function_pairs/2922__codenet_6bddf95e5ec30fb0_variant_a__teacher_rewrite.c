/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2922
 * Dataset record id: teacher::codenet_6bddf95e5ec30fb0_variant_a::grounded_direct_v1
 * sample_id: codenet_6bddf95e5ec30fb0_variant_a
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
int accumulate_strided_runs(int n, const int *data, int *active, int stride, int threshold) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        active[i] = 0;
    }

    for (int base = 0; base < stride; ++base) {
        int run_sum = 0;
        for (int idx = base; idx < n; idx += stride) {
            int v = data[idx];
            if (v >= threshold) {
                run_sum += v;
                active[idx] = 1;
            } else {
                if (run_sum > 0) {
                    total += run_sum;
                    run_sum = 0;
                }
            }
        }
        if (run_sum > 0) {
            total += run_sum;
        }
    }

    for (int i = 1; i < n; ++i) {
        if (active[i - 1] == 1 && active[i] == 0) {
            total -= data[i - 1] / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_runs(int n, const int *data, int *active, int stride, int threshold)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(active + i, zeros, vl);
        i += (int)vl;
    }

    for (int base = 0; base < stride; ++base) {
        int run_sum = 0;
        for (int idx = base; idx < n; idx += stride) {
            int v = data[idx];
            if (v >= threshold) {
                run_sum += v;
                active[idx] = 1;
            } else {
                if (run_sum > 0) {
                    total += run_sum;
                    run_sum = 0;
                }
            }
        }
        if (run_sum > 0) {
            total += run_sum;
        }
    }

    if (n > 1) {
        const int len = n - 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)len);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        int idx = 0;
        int remain = len;
        while (remain >= (int)vl) {
            vint32m1_t vprev = __riscv_vle32_v_i32m1(active + idx, vl);
            vint32m1_t vcurr = __riscv_vle32_v_i32m1(active + idx + 1, vl);
            vbool32_t mprev1 = __riscv_vmseq_vx_i32m1_b32(vprev, 1, vl);
            vbool32_t mcurr0 = __riscv_vmseq_vx_i32m1_b32(vcurr, 0, vl);
            vbool32_t m = __riscv_vmand_mm_b32(mprev1, mcurr0, vl);

            vint32m1_t vdata = __riscv_vle32_v_i32m1(data + idx, vl);
            vint32m1_t vshift = __riscv_vsra_vx_i32m1(vdata, 1, vl);
            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdata, 31, vl);
            vint32m1_t vlsb = __riscv_vand_vx_i32m1(vdata, 1, vl);
            vint32m1_t vcorr = __riscv_vand_vv_i32m1(vsign, vlsb, vl);
            vint32m1_t vhalf = __riscv_vadd_vv_i32m1(vshift, vcorr, vl);

            vint64m2_t vhalf_w = __riscv_vwadd_vx_i64m2(vhalf, 0, vl);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, vhalf_w, vl);

            idx += (int)vl;
            remain -= (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vs = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
        long partial = 0;
        __riscv_vse64_v_i64m1(&partial, vs, 1);
        long long adj_sum = (long long)partial;

        for (int i = 0; i < remain; ++i) {
            int j = idx + i;
            if (active[j] == 1 && active[j + 1] == 0) {
                adj_sum += (long long)(data[j] / 2);
            }
        }
        total -= (int)adj_sum;
    }

    return total;
}

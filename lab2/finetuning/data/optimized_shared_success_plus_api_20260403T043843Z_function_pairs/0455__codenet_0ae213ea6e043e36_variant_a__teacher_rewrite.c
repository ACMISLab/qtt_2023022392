/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0455
 * Dataset record id: teacher::codenet_0ae213ea6e043e36_variant_a::grounded_direct_v1
 * sample_id: codenet_0ae213ea6e043e36_variant_a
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
void smooth_strided_signal(const int *input, int n, int stride, int radius, int threshold, int *output) {
    if (stride < 1) stride = 1;
    if (radius < 1) radius = 1;

    for (int i = 0; i < n; ++i) {
        int acc = input[i];
        int weight = 1;
        const int *base = input + i;

        for (int k = 1; k <= radius; ++k) {
            int offset = k * stride;
            int local = 0;

            if (i - offset >= 0) {
                int v = *(base - offset);
                local += (v >= threshold) ? v : (v - threshold);
                ++weight;
            }
            if (i + offset < n) {
                int v = *(base + offset);
                local += (v >= threshold) ? v : (v - threshold);
                ++weight;
            }

            if (local > 0) {
                acc += local;
            } else {
                acc += local / 2;
            }
        }

        output[i] = acc / weight;
        if (output[i] < threshold && input[i] > threshold) {
            output[i] = (output[i] + input[i]) / 2;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_strided_signal(const int *input, int n, int stride, int radius, int threshold,
                           int *output)
{
    if (stride < 1) {
        stride = 1;
    }
    if (radius < 1) {
        radius = 1;
    }
    if (n <= 0) {
        return;
    }

    long long max_off_ll = (long long)radius * (long long)stride;
    int max_off = (max_off_ll > (long long)n) ? n : (int)max_off_ll;
    int core_start = max_off;
    int core_end = n - max_off;

    for (int i = 0; i < core_start; ++i) {
        int acc = input[i];
        int weight = 1;
        const int *base = input + i;

        for (int k = 1; k <= radius; ++k) {
            int offset = k * stride;
            int local = 0;

            if (i - offset >= 0) {
                int v = *(base - offset);
                local += (v >= threshold) ? v : (v - threshold);
                ++weight;
            }
            if (i + offset < n) {
                int v = *(base + offset);
                local += (v >= threshold) ? v : (v - threshold);
                ++weight;
            }

            if (local > 0) {
                acc += local;
            } else {
                acc += local / 2;
            }
        }

        int outv = acc / weight;
        if (outv < threshold && input[i] > threshold) {
            outv = (outv + input[i]) / 2;
        }
        output[i] = outv;
    }

    if (core_start < core_end) {
        const int wconst = 1 + (radius * 2);

        for (int i = core_start; i < core_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(core_end - i));
            vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)&input[i], vl);
            vint32m1_t vacc = vin;

            for (int k = 1; k <= radius; ++k) {
                int offset = k * stride;
                const int32_t *pleft = (const int32_t *)&input[i - offset];
                const int32_t *pright = (const int32_t *)&input[i + offset];

                vint32m1_t vleft = __riscv_vle32_v_i32m1(pleft, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(pright, vl);

                vbool32_t mlt_left =
                    __riscv_vmslt_vx_i32m1_b32(vleft, threshold, vl);
                vleft = __riscv_vsub_vx_i32m1_m(mlt_left, vleft, threshold, vl);

                vbool32_t mlt_right =
                    __riscv_vmslt_vx_i32m1_b32(vright, threshold, vl);
                vright = __riscv_vsub_vx_i32m1_m(mlt_right, vright, threshold, vl);

                vint32m1_t vlocal = __riscv_vadd_vv_i32m1(vleft, vright, vl);

                vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vlocal, 1, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vlocal, 0, vl);
                vint32m1_t vodd = __riscv_vand_vx_i32m1(vlocal, 1, vl);
                vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
                vbool32_t mfix = __riscv_vmand_mm_b32(mneg, modd, vl);
                vhalf = __riscv_vadd_vx_i32m1_m(mfix, vhalf, 1, vl);

                vbool32_t mgt0 = __riscv_vmsgt_vx_i32m1_b32(vlocal, 0, vl);
                vbool32_t mle0 = __riscv_vmsle_vx_i32m1_b32(vlocal, 0, vl);
                vacc = __riscv_vadd_vv_i32m1_m(mgt0, vacc, vlocal, vl);
                vacc = __riscv_vadd_vv_i32m1_m(mle0, vacc, vhalf, vl);
            }

            vint32m1_t vout = __riscv_vdiv_vx_i32m1(vacc, wconst, vl);

            vbool32_t mout_lt = __riscv_vmslt_vx_i32m1_b32(vout, threshold, vl);
            vbool32_t min_gt = __riscv_vmsgt_vx_i32m1_b32(vin, threshold, vl);
            vbool32_t mblend = __riscv_vmand_mm_b32(mout_lt, min_gt, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vout, vin, vl);
            vint32m1_t vavg = __riscv_vsra_vx_i32m1(vsum, 1, vl);
            vbool32_t msum_neg = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vl);
            vint32m1_t vsum_odd = __riscv_vand_vx_i32m1(vsum, 1, vl);
            vbool32_t msum_odd = __riscv_vmsne_vx_i32m1_b32(vsum_odd, 0, vl);
            vbool32_t msum_fix = __riscv_vmand_mm_b32(msum_neg, msum_odd, vl);
            vavg = __riscv_vadd_vx_i32m1_m(msum_fix, vavg, 1, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vavg, vout, vl);
            vout = __riscv_vadd_vv_i32m1_m(mblend, vout, vdiff, vl);

            __riscv_vse32_v_i32m1((int32_t *)&output[i], vout, vl);
            i += (int)vl;
        }
    }

    for (int i = core_end; i < n; ++i) {
        int acc = input[i];
        int weight = 1;
        const int *base = input + i;

        for (int k = 1; k <= radius; ++k) {
            int offset = k * stride;
            int local = 0;

            if (i - offset >= 0) {
                int v = *(base - offset);
                local += (v >= threshold) ? v : (v - threshold);
                ++weight;
            }
            if (i + offset < n) {
                int v = *(base + offset);
                local += (v >= threshold) ? v : (v - threshold);
                ++weight;
            }

            if (local > 0) {
                acc += local;
            } else {
                acc += local / 2;
            }
        }

        int outv = acc / weight;
        if (outv < threshold && input[i] > threshold) {
            outv = (outv + input[i]) / 2;
        }
        output[i] = outv;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2215
 * Dataset record id: teacher::codenet_5078165f35b12044_variant_a::grounded_direct_v1
 * sample_id: codenet_5078165f35b12044_variant_a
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
int cumulative_divisor_pressure(const int *values, int n, int limit, int *freq, int *prefix_pressure) {
    if (!values || !freq || !prefix_pressure || limit <= 0) {
        return 0;
    }

    for (int i = 0; i <= limit; ++i) {
        freq[i] = 0;
        prefix_pressure[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v > 0 && v <= limit) {
            freq[v] += 1;
        }
    }

    for (int base = 1; base <= limit; ++base) {
        int pressure = 0;
        for (int idx = base; idx <= limit; idx += base) {
            int count = freq[idx];
            if (count == 0) {
                continue;
            }
            if (((idx / base) & 1) == 0) {
                pressure += count * 2;
            } else {
                pressure += count;
            }
        }
        prefix_pressure[base] = pressure;
    }

    int running = 0;
    for (int i = 1; i <= limit; ++i) {
        if (prefix_pressure[i] > i) {
            running += prefix_pressure[i];
        } else if (i > 1 && freq[i - 1] > freq[i]) {
            running += (freq[i - 1] - freq[i]);
        } else {
            running += 1;
        }
        prefix_pressure[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cumulative_divisor_pressure(const int *values, int n, int limit, int *freq, int *prefix_pressure)
{
    if (!values || !freq || !prefix_pressure || limit <= 0) {
        return 0;
    }

    {
        int total = limit + 1;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(freq + i, vz, vl);
            __riscv_vse32_v_i32m1(prefix_pressure + i, vz, vl);
            i += (int)vl;
        }
    }

    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v > 0 && v <= limit) {
            freq[v] += 1;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int base = 1; base <= limit; ++base) {
        int count = limit / base;
        ptrdiff_t stride_bytes = (ptrdiff_t)base * (ptrdiff_t)sizeof(int);

        vint32m1_t vacc = vzero;
        for (int k = 0; k < count; k += (int)vlmax) {
            size_t remaining = (size_t)(count - k);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
            const int *p = freq + (k + 1) * base;
            vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, p, stride_bytes, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, v, vlmax);
        }
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int sum_base = __riscv_vmv_x_s_i32m1_i32(vsum);

        int sum_2base = 0;
        if (base <= (limit >> 1)) {
            int base2 = base << 1;
            int count2 = limit / base2;
            ptrdiff_t stride2_bytes = stride_bytes << 1;

            vint32m1_t vacc2 = vzero;
            for (int k = 0; k < count2; k += (int)vlmax) {
                size_t remaining = (size_t)(count2 - k);
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
                const int *p = freq + (k + 1) * base2;
                vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, p, stride2_bytes, vlmax);
                vacc2 = __riscv_vadd_vv_i32m1_m(m, vacc2, v, vlmax);
            }
            vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc2, vzero, vlmax);
            sum_2base = __riscv_vmv_x_s_i32m1_i32(vsum);
        }

        prefix_pressure[base] = sum_base + sum_2base;
    }

    int running = 0;
    for (int i = 1; i <= limit; ++i) {
        if (prefix_pressure[i] > i) {
            running += prefix_pressure[i];
        } else if (i > 1 && freq[i - 1] > freq[i]) {
            running += (freq[i - 1] - freq[i]);
        } else {
            running += 1;
        }
        prefix_pressure[i] = running;
    }

    return running;
}

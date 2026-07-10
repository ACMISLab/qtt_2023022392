/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4532
 * Dataset record id: teacher::codenet_af086adaf9c83330_variant_a::grounded_direct_v1
 * sample_id: codenet_af086adaf9c83330_variant_a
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
int adaptive_stride_filter(const int *input, unsigned char *alive, int n, int stride_cap) {
    if (input == 0 || alive == 0 || n <= 0) {
        return 0;
    }

    int cap = stride_cap > 0 ? stride_cap : 1;
    for (int i = 0; i < n; ++i) {
        alive[i] = 1;
    }
    alive[0] = 0;

    for (int i = 1; i < n; ++i) {
        if (!alive[i]) {
            continue;
        }

        int step = (i % cap) + 1;
        int anchor = input[i];

        for (int j = i + step; j < n; j += step) {
            int v = input[j];
            if (v <= anchor) {
                alive[j] = 0;
            } else if (((j - i) / step) & 1) {
                anchor = v;
            }
        }
    }

    int reduced = 0;
    for (int i = 1; i < n; i += cap) {
        if (alive[i]) {
            reduced += input[i];
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adaptive_stride_filter(const int *input, unsigned char *alive, int n, int stride_cap)
{
    if (input == 0 || alive == 0 || n <= 0) {
        return 0;
    }

    int cap = stride_cap > 0 ? stride_cap : 1;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(alive + i, vone, vl);
        i += (int)vl;
    }
    alive[0] = 0;

    for (int i = 1; i < n; ++i) {
        if (!alive[i]) {
            continue;
        }

        int step = (i % cap) + 1;
        int anchor = input[i];
        for (int ordinal = 1, j = i + step; j < n; j += step, ++ordinal) {
            int v = input[j];
            if (v <= anchor) {
                alive[j] = 0;
            } else if (ordinal & 1) {
                anchor = v;
            }
        }
    }

    int reduced = 0;
    if (n > 1) {
        int count = (n + cap - 2) / cap;
        if (count > 0) {
            long in_stride = (long)cap * (long)sizeof(int);
            long alive_stride = (long)cap;

            size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

            for (int pos = 0; pos < count; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(count - pos));
                long long offset = (long long)pos * (long long)cap;

                const int *in_ptr = input + 1 + offset;
                const unsigned char *alive_ptr = alive + 1 + offset;

                vint32m4_t vin = __riscv_vlse32_v_i32m4(in_ptr, in_stride, vl);
                vuint8m1_t valive = __riscv_vlse8_v_u8m1(alive_ptr, alive_stride, vl);
                vbool8_t m_alive = __riscv_vmsne_vx_u8m1_b8(valive, 0, vl);
                vacc = __riscv_vadd_vv_i32m4_m(m_alive, vacc, vin, vl);

                pos += (int)vl;
            }

            size_t vlred = __riscv_vsetvl_e32m4((size_t)count);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlred);
            reduced = __riscv_vmv_x_s_i32m1_i32(vsum);
        }
    }

    return reduced;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4079
 * Dataset record id: teacher::codenet_9d21158d952ed2b0_variant_a::grounded_direct_v1
 * sample_id: codenet_9d21158d952ed2b0_variant_a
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
int stride_prime_tag_reduce(const int *data, int n, int stride, int *accum, unsigned char *tag) {
    int reduced_sum = 0;
    int step = (stride > 0) ? stride : 1;

    if (!data || !accum || !tag || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += step) {
        int x = *(data + i);
        int is_prime = (x >= 2);

        for (int d = 2; is_prime && d <= x / d; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        *(tag + i) = (unsigned char)is_prime;

        if (is_prime) {
            *(accum + i) = *(accum + i) + x;
            reduced_sum += *(accum + i);
        } else if ((x & 1) == 0) {
            *(accum + i) = *(accum + i) - 2;
        } else {
            *(accum + i) = *(accum + i) - 1;
        }
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_tag_reduce(const int *data, int n, int stride, int *accum, unsigned char *tag)
{
    int step = (stride > 0) ? stride : 1;

    if (!data || !accum || !tag || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += step) {
        int x = data[i];
        int is_prime = (x >= 2);

        for (int d = 2; is_prime && d <= x / d; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        tag[i] = (unsigned char)is_prime;

        if (is_prime) {
            accum[i] = accum[i] + x;
        } else if ((x & 1) == 0) {
            accum[i] = accum[i] - 2;
        } else {
            accum[i] = accum[i] - 1;
        }
    }

    int count = (n + step - 1) / step;
    ptrdiff_t byte_stride32 = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    ptrdiff_t byte_stride8 = (ptrdiff_t)step;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    for (; idx + (int)vlmax <= count; idx += (int)vlmax) {
        ptrdiff_t base = (ptrdiff_t)idx * (ptrdiff_t)step;
        vint32m1_t va = __riscv_vlse32_v_i32m1(accum + base, byte_stride32, vlmax);
        vuint8mf4_t vt = __riscv_vlse8_v_u8mf4(tag + base, byte_stride8, vlmax);
        vbool32_t m = __riscv_vmsne_vx_u8mf4_b32(vt, 0, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, va, vlmax);
    }

    if (idx < count) {
        ptrdiff_t base = (ptrdiff_t)idx * (ptrdiff_t)step;
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vint32m1_t va = __riscv_vlse32_v_i32m1(accum + base, byte_stride32, vl);
        vuint8mf4_t vt = __riscv_vlse8_v_u8mf4(tag + base, byte_stride8, vl);
        vbool32_t m = __riscv_vmsne_vx_u8mf4_b32(vt, 0, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, va, vl);
    }

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}

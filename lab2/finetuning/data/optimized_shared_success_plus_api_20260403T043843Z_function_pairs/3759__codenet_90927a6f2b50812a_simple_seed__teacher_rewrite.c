/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3759
 * Dataset record id: teacher::codenet_90927a6f2b50812a_simple_seed::grounded_direct_v1
 * sample_id: codenet_90927a6f2b50812a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int ChangeFromStringToInt(const char *restrict s, int n) {
    int x = 0;
    int d = 1;
    for (int i = n - 1; i >= 0; --i) {
        x = x + (s[i] - '0') * d;
        d *= 10;
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ChangeFromStringToInt(const char *restrict s, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t N = (size_t)n;
    size_t Np = 1;
    while (Np < N) {
        Np <<= 1;
    }
    size_t pad = Np - N;

    int32_t vals[Np];
    for (size_t i = 0; i < pad; ++i) {
        vals[i] = 0;
    }
    for (size_t i = 0; i < N; ++i) {
        vals[pad + i] = (int32_t)((int)s[i] - (int)'0');
    }

    int32_t pow10 = 10;
    for (size_t stride = 1; stride < Np; stride <<= 1) {
        for (size_t base = 0; base < Np; base += (stride << 1)) {
            size_t offset = 0;
            while (offset < stride) {
                size_t vl = __riscv_vsetvl_e32m1(stride - offset);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)&vals[base + offset], vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)&vals[base + stride + offset], vl);
                vint32m1_t vmul = __riscv_vmul_vx_i32m1(vleft, pow10, vl);
                vint32m1_t vres = __riscv_vadd_vv_i32m1(vmul, vright, vl);
                __riscv_vse32_v_i32m1(&vals[base + offset], vres, vl);
                offset += vl;
            }
        }
        if ((stride << 1) < Np) {
            pow10 *= pow10;
        }
    }

    return (int)vals[0];
}

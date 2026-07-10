/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2087
 * Dataset record id: teacher::codenet_4b374d7e00e06703_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b374d7e00e06703_simple_seed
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
void init(unsigned char *p, int N) {
    int i, j;
    for (i = 0; i < N; ++i) {
        p[i] = 1;
    }
    if (N > 0) p[0] = 0;
    if (N > 1) p[1] = 0;
    for (i = 2; i < N; ++i) {
        if (p[i]) {
            for (j = i << 1; j < N; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(unsigned char *p, int N)
{
    int i, j;

    if (N <= 0) return;

    {
        int prefix = 0;
        unsigned long addr = (unsigned long)p;
        while (prefix < N && (((addr + (unsigned long)prefix) & 3UL) != 0UL)) {
            p[prefix] = 1;
            ++prefix;
        }

        int rem = N - prefix;
        int n32 = rem >> 2;

        int idx32 = 0;
        while (idx32 < n32) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n32 - idx32));
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)0x01010101, vl);
            __riscv_vse32_v_i32m1((int32_t *)(p + prefix) + idx32, v, vl);
            idx32 += (int)vl;
        }

        for (i = prefix + (n32 << 2); i < N; ++i) {
            p[i] = 1;
        }
    }

    p[0] = 0;
    if (N > 1) p[1] = 0;

    for (i = 2; i < N; ++i) {
        if (p[i]) {
            j = i << 1;
            if (j < N) {
                ptrdiff_t stride = (ptrdiff_t)i;
                while (j < N) {
                    int remaining = (N - 1 - j) / i + 1;
                    size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                    vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1(p + j, stride, vz, vl);
                    j += (int)(vl * (size_t)i);
                }
            }
        }
    }
}

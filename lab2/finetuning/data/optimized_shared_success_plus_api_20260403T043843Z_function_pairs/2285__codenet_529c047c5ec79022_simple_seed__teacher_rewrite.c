/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2285
 * Dataset record id: teacher::codenet_529c047c5ec79022_simple_seed::grounded_direct_v1
 * sample_id: codenet_529c047c5ec79022_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int write_leading_zeros(char *out, int L, int n) {
    int tmp = n;
    int keta = 1;
    for (; tmp >= 10; tmp /= 10) {
        ++keta;
    }
    int zeros = L - keta + 1;
    if (zeros < 0) {
        zeros = 0;
    }
    for (int i = 0; i < zeros; ++i) {
        out[i] = '0';
    }
    return zeros;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int write_leading_zeros(char *out, int L, int n)
{
    int tmp = n;
    int keta = 1;
    for (; tmp >= 10; tmp /= 10) {
        ++keta;
    }
    int zeros = L - keta + 1;
    if (zeros < 0) {
        zeros = 0;
    }
    int ret = zeros;

    char *p = out;
    int z = zeros;

    if (z > 0) {
        uintptr_t addr = (uintptr_t)p;
        int mis = (int)(addr & 3u);
        if (mis != 0) {
            int prefix = 4 - mis;
            if (prefix > z) prefix = z;
            for (int i = 0; i < prefix; ++i) {
                p[i] = '0';
            }
            p += prefix;
            z -= prefix;
        }
    }

    int n32 = z >> 2;
    int rem = z & 3;

    for (int i = 0; i < n32; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n32 - i));
        vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)0x30303030, vl);
        __riscv_vse32_v_i32m1(((int32_t *)p) + i, v, vl);
        i += (int)vl;
    }

    p += (int)(n32 << 2);
    for (int i = 0; i < rem; ++i) {
        p[i] = '0';
    }

    return ret;
}

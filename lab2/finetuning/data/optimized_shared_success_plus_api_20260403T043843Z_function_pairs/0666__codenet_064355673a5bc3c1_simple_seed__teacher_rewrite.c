/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0666
 * Dataset record id: teacher::codenet_064355673a5bc3c1_simple_seed::grounded_direct_v1
 * sample_id: codenet_064355673a5bc3c1_simple_seed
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
int simple_seed(int *restrict s, int l, int len) {
    int ret = s[l] * len;
    for (int i = l; i < l + len; ++i) {
        s[i] = 0;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict s, int l, int len)
{
    int ret = s[l] * len;
    if (len <= 0) {
        return ret;
    }

    int32_t *ptr = (int32_t *)(s + l);
    size_t n = (size_t)len;
    size_t offset = 0;

    while (offset < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - offset);
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(ptr + offset, vz, vl);
        offset += vl;
    }

    return ret;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1429
 * Dataset record id: teacher::codenet_33755df4d515bd7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_33755df4d515bd7a_simple_seed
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
long long FindErase(int *restrict v, int *restrict n, int tar) {
    long long cnt = 0;
    int write = 0;
    int len = *n;
    for (int i = 0; i < len; ++i) {
        int x = v[i];
        int keep = (x != tar);
        v[write] = x;
        write += keep;
        cnt += (long long)(1 - keep);
    }
    *n = write;
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long FindErase(int *restrict v, int *restrict n, int tar)
{
    int len = *n;
    if (len <= 0) {
        *n = 0;
        return 0;
    }

    int write = 0;

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);

        vbool32_t m_keep = __riscv_vmsne_vx_i32m1_b32(vx, tar, vl);
        size_t k = __riscv_vcpop_m_b32(m_keep, vl);

        if (k) {
            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vx, m_keep, vl);
            __riscv_vse32_v_i32m1((int32_t *)(v + write), vpack, k);
            write += (int)k;
        }

        i += (int)vl;
    }

    *n = write;
    return (long long)(len - write);
}
